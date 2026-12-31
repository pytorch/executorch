# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import ctypes
import functools
import operator
import unittest
from contextlib import nullcontext
from typing import Tuple

import executorch.backends.vulkan.test.utils as test_utils
import torch
import torch.nn.functional as F
from executorch.backends.transforms.convert_dtype_pass import I64toI32
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.backends.vulkan.quantizer.vulkan_quantizer import (
    get_symmetric_quantization_config as get_vulkan_quantization_config,
    VulkanQuantizer,
)
from executorch.backends.vulkan.vulkan_preprocess import VulkanBackend
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
    XNNPACKQuantizer,
)
from executorch.exir import (
    EdgeCompileConfig,
    EdgeProgramManager,
    ExecutorchBackendConfig,
    ExecutorchProgramManager,
    to_edge_transform_and_lower,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
from executorch.extension.pybindings.portable_lib import (  # @manual
    _load_for_executorch_from_buffer,
)
from executorch.extension.pytree import tree_flatten
from torch.export import Dim, export, ExportedProgram
from torchao.quantization.granularity import PerGroup
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
from torchao.quantization.pt2e.quantizer import Quantizer
from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_
from torchao.utils import unwrap_tensor_subclass

try:
    ctypes.CDLL("libvulkan.so.1")
except:
    pass


def disable_test(reason):
    """Disable a test while still reporting it as executed.

    Some test runners do not handle skipped results consistently, so this keeps
    disabled tests visible in logs without using unittest.skip.
    """

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            print(f"DISABLED_TEST: {fn.__qualname__}: {reason}")
            return None

        return wrapper

    return decorator


def lower_module(
    model: torch.nn.Module,
    sample_inputs: Tuple[torch.Tensor],
    dynamic_shapes=None,
    compile_options=None,
) -> EdgeProgramManager:
    compile_options = dict(compile_options or {})
    if dynamic_shapes is not None:
        compile_options["require_dynamic_shapes"] = True

    edge_compile_config = EdgeCompileConfig(
        _skip_dim_order=False,  # TODO(T182928844): Delegate dim order op to backend.
    )

    program: ExportedProgram = export(
        model, sample_inputs, dynamic_shapes=dynamic_shapes, strict=True
    )

    edge_program = to_edge_transform_and_lower(
        program,
        compile_config=edge_compile_config,
        partitioner=[VulkanPartitioner(compile_options)],
    )

    return edge_program


def quantize_and_lower_module(
    model: torch.nn.Module,
    sample_inputs: Tuple[torch.Tensor],
    quantizer: Quantizer,
    dynamic_shapes=None,
) -> EdgeProgramManager:
    compile_options = {}
    if dynamic_shapes is not None:
        compile_options["require_dynamic_shapes"] = True

    edge_compile_config = EdgeCompileConfig(
        _skip_dim_order=False,  # TODO(T182928844): Delegate dim order op to backend.
    )

    program = export(
        model, sample_inputs, dynamic_shapes=dynamic_shapes, strict=True
    ).module()

    program = prepare_pt2e(program, quantizer)
    # Calibrate
    program(*sample_inputs)

    program = convert_pt2e(program)

    program = export(program, sample_inputs, dynamic_shapes=dynamic_shapes)

    edge_program = to_edge_transform_and_lower(
        program,
        compile_config=edge_compile_config,
        transform_passes=[
            I64toI32(edge_compile_config._skip_dim_order),
        ],
        partitioner=[VulkanPartitioner(compile_options)],
    )

    return edge_program


class TestVulkanBackend(unittest.TestCase):
    def assert_outputs_equal(
        self,
        model_output,
        ref_output,
        atol=1e-03,
        rtol=1e-03,
        first_output_only=False,
        equal_nan=True,
    ):
        """
        Helper testing function that asserts that the model output and the reference output
        are equal with some tolerance. Due to numerical differences between eager mode and
        the Vulkan's backend, we relax the detal such that default absolute
        tolerance is 1e-3. and default relative tolerance is 1e-3.
        """

        # Compare the result from executor and eager mode direclty
        if isinstance(ref_output, tuple) or isinstance(ref_output, list):
            # Multiple outputs executor always returns tuple, even if there is one output
            self.assertTrue(len(ref_output) == len(model_output))
            if first_output_only:
                result = torch.allclose(
                    model_output[0],
                    ref_output[0],
                    atol=atol,
                    rtol=rtol,
                    equal_nan=equal_nan,
                )
                if not result:
                    test_utils.print_tensor_comparison_errors(
                        model_output[0], ref_output[0], atol, rtol
                    )
                self.assertTrue(result)
            else:
                for i in range(len(ref_output)):
                    result = torch.allclose(
                        model_output[i],
                        ref_output[i],
                        atol=atol,
                        rtol=rtol,
                        equal_nan=equal_nan,
                    )
                    if not result:
                        print(f"\n=== Output {i} comparison failed ===")
                        test_utils.print_tensor_comparison_errors(
                            model_output[i], ref_output[i], atol, rtol
                        )
                    self.assertTrue(result)
        else:
            # If one output, eager returns tensor while executor tuple of size 1
            result = torch.allclose(
                model_output[0],
                ref_output,
                atol=atol,
                rtol=rtol,
                equal_nan=equal_nan,
            )
            if not result:
                test_utils.print_tensor_comparison_errors(
                    model_output[0], ref_output, atol, rtol
                )
            self.assertTrue(result)

    def check_no_delegation(self, et_program: ExecutorchProgramManager):
        self.assertEqual(
            len(et_program.executorch_program.execution_plan[0].delegates),
            0,
        )
        return

    def check_vk_delegation(self, et_program: ExecutorchProgramManager):
        self.assertEqual(
            et_program.executorch_program.execution_plan[0].delegates[0].id,
            VulkanBackend.__name__,
        )

    def run_delegated_model_and_check_output(
        self,
        et_program: ExecutorchProgramManager,
        model: torch.nn.Module,
        sample_inputs: Tuple[torch.Tensor],
        atol=1e-03,
        rtol=1e-01,
        test_inputs=None,
        first_output_only=False,
    ):
        executorch_module = _load_for_executorch_from_buffer(et_program.buffer)
        inputs_flattened, _ = tree_flatten(sample_inputs)

        model_output = executorch_module.run_method("forward", tuple(inputs_flattened))
        ref_output = model(*sample_inputs)

        self.assert_outputs_equal(
            model_output,
            ref_output,
            atol=atol,
            rtol=rtol,
            first_output_only=first_output_only,
        )

        if test_inputs is not None:
            for test_input in test_inputs:
                test_inputs_flattened, _ = tree_flatten(test_input)
                model_output = executorch_module.run_method(
                    "forward", tuple(test_inputs_flattened)
                )
                ref_output = model(*test_input)

                self.assert_outputs_equal(
                    model_output,
                    ref_output,
                    atol=atol,
                    rtol=rtol,
                    first_output_only=first_output_only,
                )

    def lower_module_and_test_output(
        self,
        model: torch.nn.Module,
        sample_inputs: Tuple[torch.Tensor],
        atol=1e-03,
        rtol=1e-01,
        dynamic_shapes=None,
        test_inputs=None,
        first_output_only=False,
        expect_no_delegates=False,
        compile_options=None,
    ):
        """
        Helper testing function that takes a torch.nn.Module and lowers it to Vulkan with
        the given sample inputs. It then runs the lowered module and compares its
        outputs with the outputs of the eager module.
        """

        # Validate that the model can execute in eager mode
        model.eval()
        model(*sample_inputs)

        edge_program = lower_module(
            model,
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            compile_options=compile_options,
        )

        et_program = edge_program.to_executorch()

        if expect_no_delegates:
            self.check_no_delegation(et_program)
            return

        self.check_vk_delegation(et_program)

        self.run_delegated_model_and_check_output(
            et_program,
            model,
            sample_inputs,
            atol,
            rtol,
            test_inputs=test_inputs,
            first_output_only=first_output_only,
        )

    def test_vulkan_backend_add(self):
        # This test is the simplest test by manually lowering some submodules, we can use paritioner
        # for auto detecting lowerable parts.
        class AddModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y, w):
                z = x + y
                z = z + x
                z = z + x
                z = z + w
                z = w + z
                z = z + 3  # test scalar broadcasting
                return z

        add_module = AddModule()
        sample_inputs = (
            torch.rand(size=(2, 3), dtype=torch.float32),
            torch.rand(size=(2, 3), dtype=torch.float32),
            torch.rand(size=(2, 1), dtype=torch.float32),  # test broadcasting
        )

        self.lower_module_and_test_output(add_module, sample_inputs)

        sample_inputs = (
            torch.rand(size=(4, 5, 2, 3), dtype=torch.float32),
            torch.rand(size=(4, 5, 2, 3), dtype=torch.float32),
            torch.rand(
                size=(2, 3), dtype=torch.float32
            ),  # test broadcasting on packed dim
        )

        self.lower_module_and_test_output(add_module, sample_inputs)

    def test_vulkan_backend_add_int(self):
        class AddIntModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                z = x + y
                return z

        add_int_module = AddIntModule()
        sample_inputs = (
            torch.randint(low=-100, high=100, size=(2, 3), dtype=torch.int32),
            torch.randint(low=-100, high=100, size=(2, 3), dtype=torch.int32),
        )

        self.lower_module_and_test_output(add_int_module, sample_inputs)

    def test_vulkan_backend_zero_dim_tensor(self):
        class ZeroDimModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.zero = torch.full([], 1.3, dtype=torch.float32)

            def forward(self, x):
                return x + self.zero

        internal_data_module = ZeroDimModule()
        sample_inputs = (torch.rand(size=(2, 3), dtype=torch.float32),)
        self.lower_module_and_test_output(internal_data_module, sample_inputs)

    def test_vulkan_backend_internal_data(self):
        class InternalDataModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.rand(size=(2, 3), dtype=torch.float32)

            def forward(self, x, y):
                inter1 = torch.add(x, y, alpha=2)
                inter2 = torch.add(x, y, alpha=3.14)
                inter3 = inter1 * self.weight
                inter4 = inter2 * self.weight
                return inter4 - inter3

        internal_data_module = InternalDataModule()
        sample_inputs = (
            torch.rand(size=(2, 3), dtype=torch.float32),
            torch.rand(size=(2, 3), dtype=torch.float32),
        )

        self.lower_module_and_test_output(internal_data_module, sample_inputs)

    def test_vulkan_backend_sub(self):
        class SubModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                z = torch.sub(x, y, alpha=2)
                z = torch.sub(z, x, alpha=3.14)
                z = z - x
                return z

        sub_module = SubModule()
        sample_inputs = (
            torch.rand(size=(2, 3), dtype=torch.float32),
            torch.rand(size=(2, 3), dtype=torch.float32),
        )

        self.lower_module_and_test_output(sub_module, sample_inputs)

    def test_vulkan_backend_mul(self):
        class MulModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                z = x * y
                z = z * x
                z = z * x
                return z

        mul_module = MulModule()
        sample_inputs = (
            torch.rand(size=(2, 3), dtype=torch.float32),
            torch.rand(size=(2, 3), dtype=torch.float32),
        )

        self.lower_module_and_test_output(mul_module, sample_inputs)

    def test_vulkan_backend_div(self):
        class DivModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                z = x / y
                z = z / x
                z = z / x
                return z

        div_module = DivModule()
        sample_inputs = (
            torch.rand(size=(2, 3), dtype=torch.float32),
            torch.rand(size=(2, 3), dtype=torch.float32),
        )

        self.lower_module_and_test_output(div_module, sample_inputs)

    def test_vulkan_backend_arithmetic(self):
        class ArithmeticModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.rand(size=(2, 3), dtype=torch.float32)

            def forward(self, x, y):
                z = x + y
                z = z - x
                z = z / x
                z = z * self.weight
                return z

        arithmetic_module = ArithmeticModule()
        sample_inputs = (
            torch.rand(size=(2, 3), dtype=torch.float32),
            torch.rand(size=(2, 3), dtype=torch.float32),
        )

        self.lower_module_and_test_output(arithmetic_module, sample_inputs)

    def test_vulkan_backend_floor_div(self):
        class FloorDivModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                z = x // y
                return z

        floor_div_module = FloorDivModule()
        sample_inputs = (
            torch.rand(size=(2, 3), dtype=torch.float32) * 10.0,
            torch.rand(size=(2, 3), dtype=torch.float32) + 1.0,
        )

        # absolute tolerance is 1 because of flooring
        self.lower_module_and_test_output(
            floor_div_module, sample_inputs, atol=1.0 + 1e-03
        )

    def test_vulkan_backend_trunc_div_is_not_delegated(self):
        class TruncDivModule(torch.nn.Module):
            def forward(self, x, y):
                return torch.div(x, y, rounding_mode="trunc")

        sample_inputs = (
            torch.rand(size=(2, 3), dtype=torch.float32) * 10.0 - 5.0,
            torch.rand(size=(2, 3), dtype=torch.float32) + 1.0,
        )
        # div.Tensor_mode is implemented for rounding_mode="floor" only.
        self.lower_module_and_test_output(
            TruncDivModule(), sample_inputs, expect_no_delegates=True
        )

    def test_vulkan_backend_pow(self):
        class PowModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                z = torch.pow(x, y)
                return z

        pow_module = PowModule()
        sample_inputs = (
            torch.rand(size=(2, 3), dtype=torch.float32),
            torch.rand(size=(2, 3), dtype=torch.float32),
        )

        self.lower_module_and_test_output(pow_module, sample_inputs)

    def lower_unary_module_and_test_output(self, module):
        batch = Dim("batch", max=8)
        sample_inputs = (torch.randn(8, 16, 96, 92),)

        dynamic_shapes = {"x": {0: batch}}
        test_inputs = [
            (torch.randn(3, 14, 15, 92),),
            (torch.randn(6, 5, 35, 89),),
            (torch.randn(7, 9, 32, 38),),
        ]

        self.lower_module_and_test_output(
            module,
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
        )

    def test_vulkan_backend_clamp(self):
        class ClampModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.clamp(x, min=-3.14)

        self.lower_unary_module_and_test_output(ClampModule())

    def test_vulkan_backend_clamp_int(self):
        class ClampModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.clamp(x, min=-3)

        sample_inputs = (
            torch.randint(low=-100, high=100, size=(5, 5), dtype=torch.int32),
        )

        self.lower_module_and_test_output(ClampModule(), sample_inputs)

    def test_vulkan_backend_clamp_int64(self):
        class ClampModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.clamp(x, min=-3)

        sample_inputs = (
            torch.randint(low=-100, high=100, size=(5, 5), dtype=torch.int64),
        )

        self.lower_module_and_test_output(ClampModule(), sample_inputs)

    def test_vulkan_backend_dynamic_float_clamp(self):
        class ClampModule(torch.nn.Module):
            def forward(self, x):
                return torch.clamp(x, max=x.shape[0])

        sample_inputs = (torch.arange(32).reshape(8, 4).float(),)
        length = Dim("length", min=2, max=16)
        self.lower_module_and_test_output(
            ClampModule(),
            sample_inputs,
            dynamic_shapes={"x": {0: length}},
            test_inputs=[(torch.arange(12).reshape(3, 4).float(),)],
        )

    def test_vulkan_backend_cos(self):
        class CosModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.cos(x)

        self.lower_unary_module_and_test_output(CosModule())

    def test_vulkan_backend_hardtanh(self):
        class HardTanHModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.tanh = torch.nn.Hardtanh(min_val=-3.14, max_val=6.28)

            def forward(self, x):
                return self.tanh(x)

        self.lower_unary_module_and_test_output(HardTanHModule())

    def test_vulkan_backend_exp(self):
        class ExpModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.exp(x)

        self.lower_unary_module_and_test_output(ExpModule())

    def test_vulkan_backend_neg(self):
        class NegModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.neg(x)

        self.lower_unary_module_and_test_output(NegModule())

    def test_vulkan_backend_sin(self):
        class SinModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.sin(x)

        self.lower_unary_module_and_test_output(SinModule())

    def test_vulkan_backend_relu(self):
        class ReLUModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.relu(x)

        self.lower_unary_module_and_test_output(ReLUModule())

    def test_vulkan_backend_sqrt(self):
        class SqrtModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.sqrt(x)

        self.lower_unary_module_and_test_output(SqrtModule())

    def test_vulkan_backend_hardshrink(self):
        class HardshrinkModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.hardshrink = torch.nn.Hardshrink(lambd=0.3)

            def forward(self, x):
                return self.hardshrink(x)

        self.lower_unary_module_and_test_output(HardshrinkModule())

    def test_vulkan_backend_max_pool2d(self):
        class MaxPool2dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.max_pool = torch.nn.MaxPool2d(
                    kernel_size=(2, 3),
                    stride=(1, 1),
                    padding=0,
                    dilation=1,
                    ceil_mode=False,
                    return_indices=True,
                )

            def forward(self, x):
                return self.max_pool(x)

        max_pool2d_module = MaxPool2dModule()
        sample_inputs = (torch.randn(5, 13, 55, 68),)

        batch = Dim("batch", max=8)
        dynamic_shapes = {"x": {0: batch}}
        test_inputs = [
            (torch.randn(3, 13, 15, 9),),
            (torch.randn(1, 1, 4, 6),),
            (torch.randn(5, 10, 50, 40),),
        ]
        self.lower_module_and_test_output(
            max_pool2d_module,
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
            first_output_only=True,
        )

    def test_vulkan_backend_avg_pool2d(self):
        class AvgPool2dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.avg_pool = torch.nn.AvgPool2d(
                    kernel_size=(4, 4),
                    stride=(4, 4),
                    padding=(0, 0),
                    ceil_mode=True,
                    count_include_pad=True,
                    divisor_override=None,
                )

            def forward(self, x):
                return self.avg_pool(x)

        avg_pool2d_module = AvgPool2dModule()
        sample_inputs = (torch.randn(5, 13, 55, 68),)

        batch = Dim("batch", max=8)
        dynamic_shapes = {"x": {0: batch}}
        test_inputs = [
            (torch.randn(3, 13, 15, 9),),
            (torch.randn(1, 1, 4, 6),),
            (torch.randn(5, 10, 50, 40),),
        ]
        self.lower_module_and_test_output(
            avg_pool2d_module,
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
        )

    def test_vulkan_backend_abs(self):
        class AbsModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.abs(x)

        self.lower_unary_module_and_test_output(AbsModule())

    def test_vulkan_backend_sigmoid(self):
        class SigmoidModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.sigmoid(x)

        self.lower_unary_module_and_test_output(SigmoidModule())

    def test_vulkan_backend_tanh(self):
        class TanhModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.tanh(x)

        self.lower_unary_module_and_test_output(TanhModule())

    def test_vulkan_backend_linear(self):
        class LinearModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(128, 64, bias=False)

            def forward(self, x):
                return self.linear(x)

        module = LinearModule()
        sample_inputs = (torch.rand(size=(32, 128), dtype=torch.float32),)
        batch = Dim("batch", max=32)
        dynamic_shapes = {"x": {0: batch}}

        test_inputs = [
            (torch.rand(15, 128),),
            (torch.rand(6, 128),),
            (torch.rand(30, 128),),
            (torch.rand(20, 128),),
            (torch.rand(19, 128),),
        ]

        self.lower_module_and_test_output(
            module,
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
        )

    def test_vulkan_backend_partial(self):
        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)
                self.offset_1 = torch.rand(size=(2, 10), dtype=torch.float32)
                self.offset_2 = torch.rand(size=(2, 10), dtype=torch.float32)

            def forward(self, x):
                return self.linear(x + self.offset_1) - self.offset_2

        model = SimpleModel()
        sample_inputs = (torch.rand(size=(2, 10), dtype=torch.float32),)

        self.lower_module_and_test_output(model, sample_inputs)

    def test_vulkan_backend_index_tensor_higher_rank_self(self):
        # `table[positions]` with a 2-D table, the shape RoPE uses to look up
        # its precomputed frequencies. The gather only ever needed `indices` to
        # be 1-D -- `self`'s trailing dims come through unchanged -- but the
        # support check used to require a 1-D `self` too, and the buffer shader
        # only read `self[idx, 0, 0, 0]`.
        class Gather(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("table", torch.rand(32, 8))

            def forward(self, positions):
                return self.table[positions] * 2.0

        sample_inputs = (torch.arange(5, dtype=torch.int32),)

        self.lower_module_and_test_output(Gather(), sample_inputs)

    @disable_test(
        "Currently this test is failing due to weird partitioning because the eq scalar"
        "operator is not supported yet. Re-enable when the operator is supported."
    )
    def test_vulkan_backend_partial_dynamic_shapes(self):
        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.branch1 = torch.nn.Sequential(
                    torch.nn.Linear(64, 64), torch.nn.ReLU()
                )
                self.branch2 = torch.nn.Sequential(
                    torch.nn.Linear(128, 64), torch.nn.ReLU()
                )
                self.buffer_1 = torch.ones((1, 64)) * 0.5
                self.buffer_2 = torch.ones((1, 64)) * 1.4

            def forward(self, x1, x2):
                out1 = self.branch1(x1)
                out2 = self.branch2(x2)
                return (out1 + self.buffer_1 + out2) * self.buffer_2

        model = SimpleModel()
        sample_inputs = (torch.randn(32, 64), torch.randn(32, 128))
        batch = Dim("batch", max=32)
        dynamic_shapes = {"x1": {0: batch}, "x2": {0: batch}}

        test_inputs = [
            (torch.randn(15, 64), torch.randn(15, 128)),
            (torch.randn(6, 64), torch.randn(6, 128)),
            (torch.randn(30, 64), torch.randn(30, 128)),
            (torch.randn(20, 64), torch.randn(20, 128)),
            (torch.randn(19, 64), torch.randn(19, 128)),
        ]

        self.lower_module_and_test_output(
            model, sample_inputs, dynamic_shapes=dynamic_shapes, test_inputs=test_inputs
        )

    def test_vulkan_backend_matmul(self):
        class MatMulModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.ones(size=(63, 22), dtype=torch.float32)

            def forward(self, x):
                return torch.matmul(x, self.weight)

        module = MatMulModule()
        sample_inputs = (torch.ones(size=(31, 63), dtype=torch.float32),)

        self.lower_module_and_test_output(module, sample_inputs)

    def test_vulkan_backend_addmm(self):
        class AddmmModule(torch.nn.Module):
            def __init__(self, bias_shape, beta, alpha):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(8, 16))
                self.bias = torch.nn.Parameter(torch.randn(bias_shape))
                self.beta = beta
                self.alpha = alpha

            def forward(self, x):
                return torch.addmm(
                    self.bias, x, self.weight.t(), beta=self.beta, alpha=self.alpha
                )

        for bias_shape, beta, alpha in (
            ((8,), 1.0, 1.0),
            ((8,), 2.0, 1.0),
            ((8,), 1.0, 0.5),
            ((4, 8), 1.0, 1.0),
        ):
            with self.subTest(bias_shape=bias_shape, beta=beta, alpha=alpha):
                self.lower_module_and_test_output(
                    AddmmModule(bias_shape, beta, alpha), (torch.randn(4, 16),)
                )

    def test_vulkan_backend_bmm(self):
        class BMMModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.randn(size=(4, 4, 5), dtype=torch.float32)

            def forward(self, x):
                return torch.bmm(x, self.weight)

        module = BMMModule()
        sample_inputs = (torch.randn(size=(4, 3, 4), dtype=torch.float32),)

        self.lower_module_and_test_output(module, sample_inputs)

    @disable_test(
        "Reduce shader does not support multiple reduction axes at the moment"
    )
    def test_vulkan_backend_sum_dim_list(self):
        class SumModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = torch.sum(x, (0, -1), keepdim=True)
                x = torch.sum(x, 2, keepdim=False)
                return x

        module = SumModule()
        sample_inputs = (torch.ones(size=(3, 2, 7, 5), dtype=torch.float32),)

        self.lower_module_and_test_output(
            module,
            sample_inputs,
        )

    @disable_test(
        "Reduce shader does not support multiple reduction axes at the moment"
    )
    def test_vulkan_backend_sum(self):
        class SumModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = torch.sum(x, (), keepdim=True)
                x = torch.sum(x)
                return x

        module = SumModule()
        sample_inputs = (torch.rand(size=(3, 2, 7, 5), dtype=torch.float32),)

        self.lower_module_and_test_output(
            module,
            sample_inputs,
        )

    def test_vulkan_backend_conv2d(self):
        class Conv2dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    in_channels=6,
                    out_channels=8,
                    kernel_size=(3, 3),
                    padding=(2, 3),
                    stride=(1, 2),
                    dilation=1,
                    groups=1,
                    bias=True,
                )

            def forward(self, x):
                return self.conv(x)

        conv2d_module = Conv2dModule()
        sample_inputs = (torch.randn(size=(1, 6, 40, 50), dtype=torch.float32),)

        self.lower_module_and_test_output(
            conv2d_module,
            sample_inputs,
        )

    def test_vulkan_backend_conv_transpose2d(self):
        class ConvTranspose2dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.ConvTranspose2d(
                    in_channels=6,
                    out_channels=8,
                    kernel_size=(3, 3),
                    padding=(2, 3),
                    stride=(1, 2),
                    output_padding=(0, 1),
                    dilation=1,
                    groups=1,
                    bias=True,
                )

            def forward(self, x):
                return self.conv(x)

        conv_transpose2d_module = ConvTranspose2dModule()
        sample_inputs = (torch.randn(size=(1, 6, 40, 50), dtype=torch.float32),)

        self.lower_module_and_test_output(
            conv_transpose2d_module,
            sample_inputs,
        )

    def test_vulkan_backend_conv2d_dw(self):
        class Conv2dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    in_channels=8,
                    out_channels=8,
                    kernel_size=3,
                    padding=1,
                    groups=8,
                    bias=True,
                )

            def forward(self, x):
                return self.conv(x)

        conv2d_module = Conv2dModule()
        sample_inputs = (torch.randn(size=(1, 8, 72, 96), dtype=torch.float32),)

        self.lower_module_and_test_output(
            conv2d_module,
            sample_inputs,
        )

    def test_vulkan_backend_conv2d_dw_generic_shader_strided(self):
        # A depthwise kernel that is neither 3x3 nor 5x5 runs on the generic
        # conv2d_dw shader, which handles any stride / dilation combination
        # itself (there is no conv2d_dw_sned variant). Before the shader
        # picker was fixed this failed at load with "Could not find
        # ShaderInfo with name conv2d_dw_sned_float".
        class Conv2dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    in_channels=8,
                    out_channels=8,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    groups=8,
                    bias=False,
                )

            def forward(self, x):
                return self.conv(x)

        conv2d_module = Conv2dModule()
        sample_inputs = (torch.randn(size=(1, 8, 64, 64), dtype=torch.float32),)

        self.lower_module_and_test_output(
            conv2d_module,
            sample_inputs,
        )

    def test_vulkan_backend_conv2d_pw(self):
        class Conv2dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    in_channels=8,
                    out_channels=8,
                    kernel_size=1,
                    padding=1,
                    groups=1,
                    bias=True,
                )

            def forward(self, x):
                return self.conv(x)

        conv2d_module = Conv2dModule()
        sample_inputs = (torch.randn(size=(1, 8, 72, 96), dtype=torch.float32),)

        self.lower_module_and_test_output(
            conv2d_module,
            sample_inputs,
        )

    def test_vulkan_backend_conv2d_bias_false(self):
        class Conv2dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    in_channels=6,
                    out_channels=8,
                    kernel_size=(3, 3),
                    padding=(2, 3),
                    stride=(1, 2),
                    dilation=1,
                    groups=1,
                    bias=False,
                )

            def forward(self, x):
                return self.conv(x)

        conv2d_module = Conv2dModule()
        sample_inputs = (torch.randn(size=(1, 6, 40, 50), dtype=torch.float32),)

        self.lower_module_and_test_output(
            conv2d_module,
            sample_inputs,
        )

    def test_vulkan_backend_conv1d(self):
        class Conv1dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(
                    in_channels=20,
                    out_channels=10,
                    kernel_size=6,
                    stride=5,
                    padding=5,
                    dilation=3,
                    groups=5,
                    bias=True,
                )

            def forward(self, x):
                return self.conv(x)

        conv1d_module = Conv1dModule()
        sample_inputs = (torch.randn(size=(3, 20, 30), dtype=torch.float32),)

        self.lower_module_and_test_output(
            conv1d_module,
            sample_inputs,
        )

    def test_vulkan_backend_conv1d_bias_false(self):
        class Conv1dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(
                    in_channels=6,
                    out_channels=6,
                    kernel_size=3,
                    groups=6,
                    bias=False,
                )

            def forward(self, x):
                return self.conv(x)

        conv1d_module = Conv1dModule()
        sample_inputs = (torch.randn(size=(1, 6, 7), dtype=torch.float32),)

        self.lower_module_and_test_output(
            conv1d_module,
            sample_inputs,
        )

    def test_vulkan_backend_binary_op_zero_dim(self):
        # Both operands, and therefore the output, are 0-dimensional. This is
        # what a reduction to a scalar followed by arithmetic produces, e.g. the
        # log-mel normalisation in Whisper's preprocessor.
        class ZeroDimModule(torch.nn.Module):
            def forward(self, x):
                m = x.max()
                return (m - (m - 1.0)).reshape(1)

        self.lower_module_and_test_output(
            ZeroDimModule(),
            (torch.randn(size=(64,), dtype=torch.float32),),
        )

    def test_vulkan_backend_conv1d_as_conv2d(self):
        # Eligible for Conv1dAsConv2dPass: groups 1, unit dilation, kernel > 1,
        # batch 1 and out_channels >= the im2col threshold, so this lowers via
        # the conv2d im2col + GEMM path rather than conv1d.glsl.
        class Conv1dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(
                    in_channels=32,
                    out_channels=128,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=True,
                )

            def forward(self, x):
                return self.conv(x)

        conv1d_module = Conv1dModule()
        sample_inputs = (torch.randn(size=(1, 32, 64), dtype=torch.float32),)

        self.lower_module_and_test_output(
            conv1d_module,
            sample_inputs,
        )

    @disable_test("layer norm compute shader not working with swiftshader")
    def test_vulkan_backend_native_layer_norm(self):
        class NativeLayerNormModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_norm = torch.nn.LayerNorm(5)

            def forward(self, x):
                return self.layer_norm(x)

        sample_inputs = (torch.randn(size=(3, 4, 5), dtype=torch.float32),)

        self.lower_module_and_test_output(
            NativeLayerNormModule(),
            sample_inputs,
        )

    def test_vulkan_backend_rms_norm(self):
        # nn.RMSNorm fuses into et_vk.rms_norm; in fp16 its decomposition casts
        # the weight to fp32, which must not reach the op as a runtime tensor.
        for dtype, atol in ((torch.float32, 1e-3), (torch.float16, 2e-2)):
            with self.subTest(dtype=dtype):
                self.lower_module_and_test_output(
                    torch.nn.RMSNorm(64, eps=1e-6).to(dtype),
                    (torch.randn(size=(3, 7, 64), dtype=dtype),),
                    atol=atol,
                )

    def test_vulkan_backend_batch_norm(self):
        class BatchNormModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = torch.nn.BatchNorm2d(num_features=3)

            def forward(self, x):
                return self.bn(x)

        sample_inputs = (torch.randn(size=(4, 3, 2, 5), dtype=torch.float32),)

        self.lower_module_and_test_output(
            BatchNormModule(),
            sample_inputs,
        )

    def test_vulkan_backend_batch_norm_after_linear(self):
        class LinearBatchNormModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(128, 64)
                self.bn = torch.nn.BatchNorm1d(num_features=64)

            def forward(self, x):
                x = self.linear(x)
                return self.bn(x)

        sample_inputs = (torch.randn(size=(4, 128), dtype=torch.float32),)

        self.lower_module_and_test_output(
            LinearBatchNormModule(),
            sample_inputs,
        )

    def test_vulkan_backend_full(self):
        class FullModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.full(x.shape, 42.0)

        class ZerosModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.zeros(x.shape)

        class OnesModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.ones(x.shape)

        sample_inputs = (torch.randn(size=(2, 3, 4, 5), dtype=torch.float32),)

        self.lower_module_and_test_output(
            FullModule(),
            sample_inputs,
        )

        self.lower_module_and_test_output(
            ZerosModule(),
            sample_inputs,
        )

        self.lower_module_and_test_output(
            OnesModule(),
            sample_inputs,
        )

    def test_vulkan_backend_full_like(self):
        class FullLikeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.full_like(x, 42.0)

        class ZerosLikeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.zeros_like(x)

        class OnesLikeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.ones_like(x)

        sample_inputs = (torch.randn(size=(2, 3, 4, 5), dtype=torch.float32),)

        self.lower_module_and_test_output(
            FullLikeModule(),
            sample_inputs,
        )

        self.lower_module_and_test_output(
            ZerosLikeModule(),
            sample_inputs,
        )

        self.lower_module_and_test_output(
            OnesLikeModule(),
            sample_inputs,
        )

    def test_vulkan_backend_upsample_nearest2d(self):
        class UpsampleNearest2d(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.upsample = torch.nn.Upsample(scale_factor=2, mode="nearest")

            def forward(self, x):
                return self.upsample(x)

        sample_inputs = (torch.arange(1, 5, dtype=torch.float32).view(1, 1, 2, 2),)

        self.lower_module_and_test_output(
            UpsampleNearest2d(),
            sample_inputs,
        )

    def test_vulkan_backend_grid_sampler_2d(self):
        class GridSampler2d(torch.nn.Module):
            def __init__(self, padding_mode, align_corners):
                super().__init__()
                self.padding_mode = padding_mode
                self.align_corners = align_corners

            def forward(self, x, grid):
                return torch.nn.functional.grid_sample(
                    x,
                    grid,
                    mode="bilinear",
                    padding_mode=self.padding_mode,
                    align_corners=self.align_corners,
                )

        # Deliberately push the grid past [-1, 1] on every side so the zeros
        # and border paths actually diverge; an in-range grid is identical
        # under both and would pass even with the padding branch broken.
        grid = torch.stack(
            torch.meshgrid(
                torch.linspace(-1.6, 1.6, 7),
                torch.linspace(-1.6, 1.6, 5),
                indexing="ij",
            )[::-1],
            dim=-1,
        ).unsqueeze(0)
        sample_inputs = (
            torch.rand(size=(1, 4, 6, 8), dtype=torch.float32),
            grid.contiguous(),
        )

        for padding_mode in ("zeros", "border"):
            for align_corners in (True, False):
                with self.subTest(
                    padding_mode=padding_mode, align_corners=align_corners
                ):
                    self.lower_module_and_test_output(
                        GridSampler2d(padding_mode, align_corners),
                        sample_inputs,
                    )

    def test_vulkan_backend_slice_scatter(self):
        class SliceScatter(torch.nn.Module):
            def __init__(self, dim, start, end, step):
                super().__init__()
                self.dim = dim
                self.start = start
                self.end = end
                self.step = step

            def forward(self, x, src):
                return torch.slice_scatter(
                    x, src, dim=self.dim, start=self.start, end=self.end, step=self.step
                )

        def make_input(shape, dtype):
            if dtype == torch.bool:
                return torch.rand(size=shape) > 0.5
            if dtype == torch.int32:
                return torch.randint(-100, 100, size=shape, dtype=dtype)
            return torch.rand(size=shape, dtype=dtype)

        # dim=1 with step=3 is the interleaving a YOLO pose head emits. On a
        # rank-3 tensor dim=1 is H, so those cases cover strided rows; the
        # rank-4 dim=1 cases scatter along C, the packed dim, where one output
        # texel spans four channels whose components come from src and self
        # alternately.
        cases = [
            # (self_shape, src_shape, dim, start, end, step)
            ((1, 12, 7), (1, 4, 7), 1, 0, None, 3),
            ((1, 12, 7), (1, 4, 7), 1, 1, None, 3),
            ((1, 12, 7), (1, 4, 7), 1, 2, None, 3),
            ((2, 6, 5), (2, 6, 2), 2, 1, None, 2),
            ((3, 8, 4), (2, 8, 4), 0, 1, None, 1),
            ((1, 10, 5), (1, 3, 5), 1, 1, None, 3),
            # Channel count that is not a multiple of 4.
            ((2, 6, 3, 5), (2, 3, 3, 5), 1, 1, None, 2),
            ((1, 10, 1, 5), (1, 3, 1, 5), 1, 1, None, 3),
            # Negative dim and end, and an end past the dim size.
            ((1, 12, 7), (1, 3, 7), -2, 2, -1, 3),
            ((2, 6, 5), (2, 6, 2), 2, 3, 100, 1),
        ]
        for self_shape, src_shape, dim, start, end, step in cases:
            with self.subTest(
                shape=self_shape, dim=dim, start=start, end=end, step=step
            ):
                sample_inputs = (
                    torch.rand(size=self_shape, dtype=torch.float32),
                    torch.rand(size=src_shape, dtype=torch.float32),
                )
                self.lower_module_and_test_output(
                    SliceScatter(dim, start, end, step),
                    sample_inputs,
                )

        # The rank-4 shape puts step=3 along C=10: src and self alternate
        # across the four lanes of a texel and the last texel is a tail.
        dtype_shapes = [((1, 10, 5), (1, 3, 5)), ((1, 10, 1, 5), (1, 3, 1, 5))]
        for self_shape, src_shape in dtype_shapes:
            for dtype in (torch.float16, torch.int32, torch.bool):
                with self.subTest(shape=self_shape, dtype=dtype):
                    self.lower_module_and_test_output(
                        SliceScatter(1, 1, None, 3),
                        (make_input(self_shape, dtype), make_input(src_shape, dtype)),
                    )

    def test_vulkan_backend_slice_scatter_mixed_dtype(self):
        # aten casts src to self's dtype, but the Vulkan shader needs one dtype
        # for all three tensors, so a mixed-dtype slice_scatter must stay on
        # the CPU and still produce aten's result.
        class SliceScatter(torch.nn.Module):
            def forward(self, x, src):
                return torch.slice_scatter(x, src, dim=1, start=1, step=3)

        sample_inputs = (
            torch.rand(size=(1, 10, 5), dtype=torch.float32),
            torch.randint(-100, 100, size=(1, 3, 5), dtype=torch.int32),
        )
        model = SliceScatter().eval()
        et_program = lower_module(model, sample_inputs).to_executorch()
        self.check_no_delegation(et_program)
        self.run_delegated_model_and_check_output(et_program, model, sample_inputs)

    def test_vulkan_backend_slice_scatter_huge_step(self):
        # A step near INT64_MAX selects only `start`. The window size used to
        # be computed as (end - start + step - 1) / step, which overflows
        # int64. Eager aten does the same arithmetic, so the reference is
        # built by hand instead of by running the module.
        class SliceScatter(torch.nn.Module):
            def __init__(self, step):
                super().__init__()
                self.step = step

            def forward(self, x, src):
                return torch.slice_scatter(
                    x, src, dim=0, start=0, end=8, step=self.step
                )

        int64_max = 2**63 - 1
        x = torch.rand(size=(8,), dtype=torch.float32)
        src = torch.rand(size=(1,), dtype=torch.float32)
        expected = x.clone()
        expected[0] = src[0]
        for step in (int64_max, int64_max - 7):
            with self.subTest(step=step):
                et_program = lower_module(
                    SliceScatter(step).eval(), (x, src)
                ).to_executorch()
                self.check_vk_delegation(et_program)
                executorch_module = _load_for_executorch_from_buffer(et_program.buffer)
                model_output = executorch_module.run_method("forward", (x, src))
                self.assert_outputs_equal(model_output, expected)

    def test_vulkan_backend_slice_scatter_dynamic(self):
        class SliceScatter(torch.nn.Module):
            def __init__(self, dim, start):
                super().__init__()
                self.dim = dim
                self.start = start

            def forward(self, x, src):
                return torch.slice_scatter(x, src, dim=self.dim, start=self.start)

        class SymbolicStart(torch.nn.Module):
            def forward(self, x, src):
                return torch.slice_scatter(
                    x, src, dim=1, start=x.shape[1] - src.shape[1]
                )

        # A dynamic dim other than the scattered one is read from the tensor
        # metadata at runtime, so it is delegated and must resize correctly.
        seq = Dim("seq", min=2, max=12)
        self.lower_module_and_test_output(
            SliceScatter(2, -3),
            (torch.rand(1, 12, 8), torch.rand(1, 12, 3)),
            dynamic_shapes={"x": {1: seq}, "src": {1: seq}},
            test_inputs=[(torch.rand(1, 5, 8), torch.rand(1, 5, 3))],
        )

        # The window is baked in at build time, so a dynamic scattered dim
        # (which moves a negative start) or a symbolic start must stay on CPU.
        self.lower_module_and_test_output(
            SliceScatter(1, -2),
            (torch.rand(1, 12, 8), torch.rand(1, 2, 8)),
            dynamic_shapes={"x": {1: seq}, "src": None},
            expect_no_delegates=True,
        )
        n = Dim("n", min=1, max=8)
        self.lower_module_and_test_output(
            SymbolicStart(),
            (torch.rand(1, 16, 8), torch.rand(1, 8, 8)),
            dynamic_shapes={"x": None, "src": {1: n}},
            expect_no_delegates=True,
        )

    def test_vulkan_backend_minimum(self):
        class MinimumModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                return torch.minimum(x, y)

        sample_inputs = (
            torch.rand(size=(3, 5, 6, 4), dtype=torch.float32),
            torch.rand(size=(6, 4), dtype=torch.float32),
        )

        self.lower_module_and_test_output(
            MinimumModule(),
            sample_inputs,
        )

    def test_vulkan_backend_reshape(self):
        class ReshapeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.reshape(x, [-1, x.size(-1)])

        sample_inputs = (torch.randn(size=(5, 3, 4), dtype=torch.float32),)

        self.lower_module_and_test_output(
            ReshapeModule(),
            sample_inputs,
        )

    def test_vulkan_backend_view(self):
        class ViewModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x.view([-1, x.size(-1)])

        sample_inputs = (torch.randn(size=(3, 2, 3, 4), dtype=torch.float32),)

        self.lower_module_and_test_output(
            ViewModule(),
            sample_inputs,
        )

    def test_vulkan_backend_redundant_view_to_output(self):
        # Returning a value and a redundant view of it: once the view is
        # removed, both outputs are the same node. The serializer must still
        # emit two output ids, or the runtime's argument count check fails.
        class RedundantViewToOutputModule(torch.nn.Module):
            def forward(self, x):
                y = x + 1
                return y, y.view(2, 48)

        sample_inputs = (torch.randn(size=(2, 48), dtype=torch.float32),)

        self.lower_module_and_test_output(
            RedundantViewToOutputModule(),
            sample_inputs,
        )

    def test_vulkan_backend_duplicate_output(self):
        # The same guarantee without any view involved: `all_input_nodes`
        # de-duplicates, so this loses an output slot too.
        class DuplicateOutputModule(torch.nn.Module):
            def forward(self, x):
                y = x + 1
                return y, y

        sample_inputs = (torch.randn(size=(2, 48), dtype=torch.float32),)

        self.lower_module_and_test_output(
            DuplicateOutputModule(),
            sample_inputs,
        )

    def test_vulkan_backend_buffer_mutation(self) -> None:
        class Accumulate(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(4, 4))

            def forward(self, x):
                updated = self.state * 0.5 + x
                self.state.copy_(updated)
                return updated * 2

        x = torch.ones(4, 4)
        for options in (
            {},
            {"alias_buffer_mutations": False},
            {"alias_buffer_mutations": True},
        ):
            with self.subTest(options=options):
                program = lower_module(
                    Accumulate(), (x,), compile_options=options
                ).to_executorch()
                self.check_vk_delegation(program)
                module = _load_for_executorch_from_buffer(program.buffer)
                for expected in (2.0, 3.0, 3.5):
                    self.assert_outputs_equal(
                        module.run_method("forward", (x,)), torch.full_like(x, expected)
                    )

    def test_buffer_writeback_preserves_old_values(self) -> None:
        class UpdateBoth(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("a", torch.ones(4))
                self.register_buffer("b", torch.full((4,), 2.0))

            def forward(self, x):
                new_a = self.b + x
                new_b = self.a - x
                self.a.copy_(new_a)
                self.b.copy_(new_b)
                return new_a * 2, new_b * 3

        x = torch.ones(4)
        program = lower_module(UpdateBoth(), (x,)).to_executorch()
        self.check_vk_delegation(program)
        self.run_delegated_model_and_check_output(
            program, UpdateBoth(), (x,), test_inputs=[(x * 2,)]
        )

    def test_returning_original_buffer_after_clone_removal(self) -> None:
        class ReturnOld(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(4))

            def forward(self, x):
                old = self.state.clone()
                self.state.add_(x)
                return old

        with self.assertRaisesRegex(ValueError, "original value of mutated buffer"):
            lower_module(ReturnOld(), (torch.ones(4),))

    def test_mutable_weight_cannot_be_prepacked_as_a_constant(self) -> None:
        class UpdateWeight(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.ones(4, 4))

            def forward(self, x):
                updated = torch.nn.functional.linear(x, self.weight) + self.weight
                self.weight.copy_(updated)
                return updated * 2

        with self.assertRaisesRegex(ValueError, "cannot prepack mutable buffer"):
            lower_module(UpdateWeight(), (torch.ones(4, 4),))

    def test_vulkan_backend_buffer_mutation_aliasing_user_output(self):
        # A mutated buffer returned through a redundant view, with the mutation
        # aliased onto its input. Once the view is removed the buffer-mutation
        # slot and the user output are the same node, but only the user output
        # gets a slot in the delegate call, so keeping both would leave the
        # serialized graph expecting one argument more than the call provides.
        #
        # Run it twice: the state has to carry over, which is what says the
        # mutation is really being applied in place rather than quietly
        # dropped along with its output slot.
        class MutationAliasModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(2, 48))

            def forward(self, x):
                self.state.add_(x)
                return self.state.view(2, 48)

        sample_inputs = (torch.ones(size=(2, 48), dtype=torch.float32),)
        test_inputs = [(torch.ones(size=(2, 48), dtype=torch.float32),)]

        self.lower_module_and_test_output(
            MutationAliasModule(),
            sample_inputs,
            test_inputs=test_inputs,
            compile_options={"alias_buffer_mutations": True},
        )

    def test_vulkan_backend_copy_from_user_input(self) -> None:
        class CopyInput(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(4))

            def forward(self, x):
                previous = self.state + x
                self.state.copy_(x)
                return previous, x

        first = torch.full((4,), 2.0)
        second = torch.full((4,), 5.0)
        for alias in (False, True):
            with self.subTest(alias_buffer_mutations=alias):
                program = lower_module(
                    CopyInput(),
                    (first,),
                    compile_options={"alias_buffer_mutations": alias},
                ).to_executorch()
                self.check_vk_delegation(program)
                module = _load_for_executorch_from_buffer(program.buffer)
                self.assert_outputs_equal(
                    module.run_method("forward", (first,)), (first, first)
                )
                self.assert_outputs_equal(
                    module.run_method("forward", (second,)), (first + second, second)
                )

    def test_vulkan_backend_cross_buffer_copy(self) -> None:
        class ShiftRegister(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("a", torch.zeros(4))
                self.register_buffer("b", torch.ones(4))

            def forward(self, x):
                previous = self.a + 1
                self.a.copy_(self.b)
                self.b.copy_(x)
                return previous, self.a + self.b

        first = torch.full((4,), 2.0)
        second = torch.full((4,), 5.0)
        for alias in (False, True):
            with self.subTest(alias_buffer_mutations=alias):
                program = lower_module(
                    ShiftRegister(),
                    (first,),
                    compile_options={"alias_buffer_mutations": alias},
                ).to_executorch(
                    ExecutorchBackendConfig(
                        passes=[InitializedMutableBufferPass(["b_a", "b_b"])]
                    )
                )
                self.check_vk_delegation(program)
                module = _load_for_executorch_from_buffer(program.buffer)
                self.assert_outputs_equal(
                    module.run_method("forward", (first,)),
                    (torch.ones_like(first), first + 1),
                )
                self.assert_outputs_equal(
                    module.run_method("forward", (second,)),
                    (torch.full_like(first, 2), first + second),
                )

    def test_vulkan_backend_view_chain_collapsing_to_input_shape(self):
        # A chain of views whose net effect is the original shape. Fusing the
        # chain leaves a view onto the shape it started from, which the
        # redundant-op sweep then removes; the output count must survive both
        # rewrites.
        class ViewChainModule(torch.nn.Module):
            def forward(self, x):
                y = x + 1
                z = y.view(4, 24).view(8, 12).view(2, 48)
                return y, z

        sample_inputs = (torch.randn(size=(2, 48), dtype=torch.float32),)

        self.lower_module_and_test_output(
            ViewChainModule(),
            sample_inputs,
        )

    def test_vulkan_backend_view_int(self):
        class ViewModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x.view([-1, x.size(-1)])

        sample_inputs = (torch.randint(size=(3, 6, 2, 7), high=100, dtype=torch.int32),)

        self.lower_module_and_test_output(
            ViewModule(),
            sample_inputs,
        )

    def test_vulkan_backend_unsqueeze(self):
        class UnsqueezeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = torch.unsqueeze(x, 1)
                x = torch.unsqueeze(x, 0)
                return x

        sample_inputs = (torch.randn(size=(3,), dtype=torch.float32),)

        self.lower_module_and_test_output(
            UnsqueezeModule(),
            sample_inputs,
        )

    def test_vulkan_backend_squeeze(self):
        class SqueezeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.squeeze(x, 0)

        sample_inputs = (torch.randn(size=(1, 2, 2, 1), dtype=torch.float32),)

        self.lower_module_and_test_output(
            SqueezeModule(),
            sample_inputs,
        )

    def test_vulkan_backend_select(self):
        class SelectModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x[0][3]

        sample_inputs = (torch.randn(size=(3, 6, 2, 7), dtype=torch.float32),)

        self.lower_module_and_test_output(
            SelectModule(),
            sample_inputs,
        )

    def test_vulkan_backend_permute_copy(self):
        class PermuteModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.permute(x, [3, 0, 2, 1])

        sample_inputs = (torch.randn(size=(3, 6, 2, 7), dtype=torch.float32),)

        self.lower_module_and_test_output(
            PermuteModule(),
            sample_inputs,
        )

    def test_vulkan_backend_permute_copy_int(self):
        class PermuteModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.permute(x, [3, 0, 2, 1])

        sample_inputs = (torch.randint(size=(3, 6, 2, 7), high=100, dtype=torch.int32),)

        self.lower_module_and_test_output(
            PermuteModule(),
            sample_inputs,
        )

    def test_vulkan_backend_cat(self):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y, z):
                return torch.cat([x, y, z], dim=1)

        sample_inputs = (
            torch.randn(size=(3, 6, 2, 7), dtype=torch.float32),
            torch.randn(size=(3, 1, 2, 7), dtype=torch.float32),
            torch.randn(size=(3, 9, 2, 7), dtype=torch.float32),
        )

        self.lower_module_and_test_output(
            TestModule(),
            sample_inputs,
        )

    def test_vulkan_backend_cat_promoted_inputs(self):
        class Cat(torch.nn.Module):
            def forward(self, x, y):
                return torch.cat([x, y])

        self.lower_module_and_test_output(
            Cat(), (torch.randn(2), torch.tensor([1, -2], dtype=torch.int32))
        )

    def test_vulkan_backend_cat_highdim(self):
        class OuterCat(torch.nn.Module):
            def forward(self, x, y):
                return torch.cat([x, y, x, y], dim=0)

        self.lower_module_and_test_output(
            OuterCat(), (torch.randn(2, 3, 4, 2, 5), torch.randn(1, 3, 4, 2, 5))
        )
        self.lower_module_and_test_output(
            OuterCat(), (torch.empty(0), torch.randn(1, 3, 4, 2, 5))
        )
        self.lower_module_and_test_output(
            OuterCat(),
            (torch.randn((2,) * 9), torch.randn((2,) * 9)),
            expect_no_delegates=True,
        )

    def test_vulkan_backend_cat_with_zero_size(self):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y, z, w):
                return torch.cat([x, y, z, w], dim=1)

        sample_inputs = (
            torch.randn(size=(3, 6, 2, 7), dtype=torch.float32),
            torch.randn(size=(3, 0, 2, 7), dtype=torch.float32),
            torch.randn(size=(3, 0, 2, 7), dtype=torch.float32),
            torch.randn(size=(3, 3, 2, 7), dtype=torch.float32),
        )

        self.lower_module_and_test_output(
            TestModule(),
            sample_inputs,
        )

    def test_vulkan_backend_slice(self):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x[:, 2:9:2, :]

        sample_inputs = (torch.randn(size=(3, 13, 7, 3), dtype=torch.float32),)

        self.lower_module_and_test_output(
            TestModule(),
            sample_inputs,
        )

    def test_vulkan_backend_split_with_sizes(self):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.split(x, (3, 6, 1, 3), dim=1)

        sample_inputs = (torch.randn(size=(3, 13, 7, 3), dtype=torch.float32),)

        self.lower_module_and_test_output(
            TestModule(),
            sample_inputs,
        )

    def test_vulkan_backend_split_with_sizes_dynamic(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.split(x, (3, 6, 1, 3), dim=-1)

        sample_inputs = (torch.randn(size=(1, 8, 13), dtype=torch.float32),)
        seq_len = Dim("seq_len", min=2, max=16)
        self.lower_module_and_test_output(
            TestModule(),
            sample_inputs,
            dynamic_shapes={"x": {1: seq_len}},
            test_inputs=[
                (torch.randn(size=(1, 3, 13), dtype=torch.float32),),
                (torch.randn(size=(1, 16, 13), dtype=torch.float32),),
            ],
        )

    def test_vulkan_backend_split_tensor(self):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.tensor_split(x, 2, dim=1)

        sample_inputs = (torch.randn(size=(3, 14, 7, 3), dtype=torch.float32),)

        self.lower_module_and_test_output(
            TestModule(),
            sample_inputs,
        )

    def test_vulkan_backend_clone(self):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.clone(x)

        sample_inputs = (torch.randn(size=(3, 14, 7, 3), dtype=torch.float32),)

        self.lower_module_and_test_output(
            TestModule(),
            sample_inputs,
        )

    def test_vulkan_backend_constant_pad_nd(self):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.nn.functional.pad(x, (1, 2, 3, 4, 5, 6), "constant", 24.2)

        sample_inputs = (torch.randn(size=(3, 7, 5, 11), dtype=torch.float32),)

        self.lower_module_and_test_output(
            TestModule(),
            sample_inputs,
        )

    def test_vulkan_backend_constant_pad_nd_symbolic_pad(self):
        """A pad amount derived from a dynamic dim, as LSTM padding produces.

        Without the guard this partitions and then aborts at prepack with
        "Expected value to have type IntList, got VALUELIST instead", because
        the pad list is serialized as a VALUELIST of Int/SymInt.
        """

        class TestModule(torch.nn.Module):
            def forward(self, x):
                # Pad up to a static length, the shape every unrolled LSTM
                # wants its input in.
                return torch.nn.functional.pad(x, (0, 0, 0, 16 - x.shape[1]))

        sample_inputs = (torch.randn(size=(1, 12, 8), dtype=torch.float32),)
        seq = Dim("seq", min=2, max=16)
        self.lower_module_and_test_output(
            TestModule(),
            sample_inputs,
            dynamic_shapes={"x": {1: seq}},
            test_inputs=[
                (torch.randn(size=(1, 4, 8), dtype=torch.float32),),
                (torch.randn(size=(1, 16, 8), dtype=torch.float32),),
            ],
        )

    def test_vulkan_backend_repeat(self):
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x.repeat([2, 3, 1, 2])

        sample_inputs = (torch.randn(size=(3, 7, 5, 9), dtype=torch.float32),)

        self.lower_module_and_test_output(
            TestModule(),
            sample_inputs,
        )

    def test_vulkan_backend_t_default(self):
        # aten.permute_copy.default is not enabled yet in partitioner
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                # torch.t is actually exported as aten::permute.
                return torch.t(x)

        sample_inputs = (torch.randn(size=(3, 14), dtype=torch.float32),)

        self.lower_module_and_test_output(
            TestModule(),
            sample_inputs,
        )

    @disable_test(
        "Softmax shader with shared memory does not work with swiftshader due to potential swiftshader bug"
    )
    def test_vulkan_backend_softmax(self):
        class SoftmaxModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x.softmax(dim=0)
                x = x.softmax(dim=1)
                x = x.softmax(dim=2)
                return x

        sample_inputs = (torch.randn(size=(3, 2, 7), dtype=torch.float32),)

        self.lower_module_and_test_output(
            SoftmaxModule(),
            sample_inputs,
        )

    @disable_test(
        "Softmax shader with shared memory does not work with swiftshader due to potential swiftshader bug"
    )
    def test_vulkan_backend_logsoftmax(self):
        class LogSoftmaxModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x.log_softmax(dim=0)
                x = x.log_softmax(dim=1)
                x = x.log_softmax(dim=2)
                return x

        sample_inputs = (torch.randn(size=(3, 2, 7), dtype=torch.float32),)

        self.lower_module_and_test_output(
            LogSoftmaxModule(),
            sample_inputs,
        )

    def test_vulkan_backend_gelu(self):
        class GeluModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gelu = torch.nn.GELU(approximate="tanh")

            def forward(self, x):
                return self.gelu(x)

        self.lower_unary_module_and_test_output(GeluModule())

    @disable_test(
        "Reduce shader does not support multiple reduction axes at the moment"
    )
    def test_vulkan_backend_mean(self):
        class MeanModule(torch.nn.Module):
            def __init__(self, dims, keepdim=True):
                super().__init__()
                self.dims = dims
                self.keepdim = keepdim

            def forward(self, x):
                return torch.mean(x, self.dims, keepdim=self.keepdim)

        sample_inputs = (
            torch.arange(end=2 * 3 * 2 * 5, dtype=torch.float32).reshape(2, 3, 2, 5),
        )

        self.lower_module_and_test_output(
            MeanModule(dims=[-1, -2]),
            sample_inputs,
        )

        self.lower_module_and_test_output(
            MeanModule(dims=[1]),
            sample_inputs,
        )

        self.lower_module_and_test_output(
            MeanModule(dims=[0, 1, 2, 3]),
            sample_inputs,
        )

        self.lower_module_and_test_output(
            MeanModule(dims=[-1, -2], keepdim=False),
            sample_inputs,
        )

        self.lower_module_and_test_output(
            MeanModule(dims=[1], keepdim=False),
            sample_inputs,
        )

    def test_vulkan_backend_index_select_int(self):
        class IndexSelectModule(torch.nn.Module):
            def __init__(self, dim, indices):
                super().__init__()
                self.dim = dim
                self.index = torch.tensor(indices)

            def forward(self, x):
                return torch.index_select(x, self.dim, self.index)

        sample_inputs = (torch.arange(96).reshape(2, 8, 2, 3),)

        self.lower_module_and_test_output(
            IndexSelectModule(dim=1, indices=[2, 3, 5, 6, 7]),
            sample_inputs,
        )

    def test_vulkan_backend_index_select(self):
        class IndexSelectModule(torch.nn.Module):
            def __init__(self, dim, indices):
                super().__init__()
                self.dim = dim
                self.index = torch.tensor(indices)

            def forward(self, x):
                return torch.index_select(x, self.dim, self.index)

        sample_inputs = (torch.arange(144).reshape(12, 1, 3, 4).float(),)

        self.lower_module_and_test_output(
            IndexSelectModule(dim=0, indices=[1, 3, 5, 7, 8, 9, 10, 11, 2, 3]),
            sample_inputs,
        )

    def test_vulkan_backend_index_select_batch_dynamic_channels(self):
        # Selecting along the batch dim walks the z axis in units of channel
        # texels, so the step depends on the channel count. Vary the channels
        # below the built size: a step frozen at build time reads the wrong
        # texel once the count drops.
        class IndexSelectModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.index = torch.tensor([1, 3, 0, 2])

            def forward(self, x):
                return torch.index_select(x, 0, self.index)

        sample_inputs = (torch.randn(size=(5, 8, 3, 4), dtype=torch.float32),)
        dynamic_shapes = {"x": {1: Dim("channels", min=1, max=8)}}
        test_inputs = [
            (torch.randn(5, 1, 3, 4),),
            (torch.randn(5, 3, 3, 4),),
            (torch.randn(5, 4, 3, 4),),
            (torch.randn(5, 5, 3, 4),),
            (torch.randn(5, 8, 3, 4),),
        ]

        self.lower_module_and_test_output(
            IndexSelectModule(),
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
        )

    def test_vulkan_backend_index_select_width_dynamic_shapes(self):
        class IndexSelectModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.index = torch.tensor([2, 0, 1])

            def forward(self, x):
                return torch.index_select(x, 2, self.index)

        sample_inputs = (torch.randn(size=(2, 3, 4, 6), dtype=torch.float32),)
        dynamic_shapes = {"x": {3: Dim("width", min=1, max=6)}}
        test_inputs = [
            (torch.randn(2, 3, 4, 1),),
            (torch.randn(2, 3, 4, 3),),
            (torch.randn(2, 3, 4, 6),),
        ]

        self.lower_module_and_test_output(
            IndexSelectModule(),
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
        )

    def test_vulkan_backend_index_select_channel_dynamic_shapes(self):
        # The channel path takes a separate shader and a separate resize
        # callback from the one above.
        class IndexSelectModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.index = torch.tensor([3, 1, 0, 1])

            def forward(self, x):
                return torch.index_select(x, 1, self.index)

        sample_inputs = (torch.randn(size=(2, 5, 4, 6), dtype=torch.float32),)
        dynamic_shapes = {"x": {3: Dim("width", min=1, max=6)}}
        test_inputs = [
            (torch.randn(2, 5, 4, 1),),
            (torch.randn(2, 5, 4, 4),),
            (torch.randn(2, 5, 4, 6),),
        ]

        self.lower_module_and_test_output(
            IndexSelectModule(),
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
        )

    def test_vulkan_backend_embedding_dynamic_shapes(self):
        # The output picks up the index tensor's shape, so it has to be resized
        # with it rather than left at the size it was built with.
        class EmbeddingModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(10, 8)

            def forward(self, x):
                return self.embedding(x)

        sample_inputs = (torch.randint(0, 10, (2, 6), dtype=torch.int32),)
        dynamic_shapes = {"x": {1: Dim("seq", min=1, max=6)}}
        test_inputs = [
            (torch.randint(0, 10, (2, 1), dtype=torch.int32),),
            (torch.randint(0, 10, (2, 3), dtype=torch.int32),),
            (torch.randint(0, 10, (2, 6), dtype=torch.int32),),
        ]

        self.lower_module_and_test_output(
            EmbeddingModule(),
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
        )

    def test_vulkan_backend_index_tensor_nonzero_axis(self):
        class IndexTensorModule(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim
                self.index = torch.tensor([0, 2])

            def forward(self, x):
                indices = [slice(None)] * x.dim()
                indices[self.dim] = self.index
                return x[tuple(indices)]

        sample_inputs = (torch.arange(24).reshape(1, 3, 8).float(),)
        for dim in (1, 2):
            self.lower_module_and_test_output(
                IndexTensorModule(dim),
                sample_inputs,
            )

    def test_vulkan_backend_dynamic_replicate_pad_time_reduction(self):
        class TimeReductionModule(torch.nn.Module):
            def forward(self, x):
                padded_frames = 8 * ((x.shape[1] + 7) // 8)
                x = F.pad(
                    x,
                    (0, 0, 0, padded_frames - x.shape[1]),
                    mode="replicate",
                )
                return x.view(x.shape[0], -1, 640)

        sample_inputs = (torch.randn(1, 24, 80),)
        frames = Dim("frames", min=1, max=24)
        self.lower_module_and_test_output(
            TimeReductionModule(),
            sample_inputs,
            dynamic_shapes={"x": {1: frames}},
            test_inputs=[
                (torch.randn(1, 8, 80),),
                (torch.randn(1, 9, 80),),
                (torch.randn(1, 17, 80),),
            ],
        )

    def test_vulkan_backend_dynamic_arange_float_step(self):
        class ArangeModule(torch.nn.Module):
            def __init__(self, end_scale, step):
                super().__init__()
                self.end_scale = end_scale
                self.step = step

            def forward(self, x):
                return torch.arange(0, self.end_scale * x.shape[0], self.step)

        sample_inputs = (torch.randn(8),)
        length = Dim("length", min=2, max=16)
        for end_scale, step in ((1, 0.5), (-1, -0.5)):
            with self.subTest(end_scale=end_scale, step=step):
                self.lower_module_and_test_output(
                    ArangeModule(end_scale, step),
                    sample_inputs,
                    dynamic_shapes={"x": {0: length}},
                    test_inputs=[(torch.randn(3),), (torch.randn(7),)],
                )

    def test_vulkan_backend_dynamic_arange_start(self):
        class ArangeModule(torch.nn.Module):
            def forward(self, x):
                return torch.arange(x.shape[0], 32, 2)

        sample_inputs = (torch.randn(8),)
        length = Dim("length", min=2, max=16)
        self.lower_module_and_test_output(
            ArangeModule(),
            sample_inputs,
            dynamic_shapes={"x": {0: length}},
            test_inputs=[(torch.randn(3),), (torch.randn(15),)],
        )

    def test_vulkan_backend_arange_int(self):
        class ArangeModule(torch.nn.Module):
            def __init__(self, input):
                super().__init__()
                self.input = input

            def forward(self, x):
                return torch.arange(*self.input, dtype=torch.int32)

        # `torch.arange` could take one, two or three arguments as input.
        # If only one argument is provided, it will be interpreted as `end`.
        # If two arguments are provided, the first one will be interpreted as `start`
        # and the second one will be interpreted as `end`.
        # If three arguments are provided, the first one will be interpreted as `start`,
        # the second one will be interpreted as `end` and the third one will be
        # interpreted as `step`.
        inputs = [
            [1],
            [-3, 5],
            [1, 11, 2],
            [12, 1, -2],
        ]
        for i in inputs:
            self.lower_module_and_test_output(
                ArangeModule(i),
                (torch.randn(size=(1,), dtype=torch.float32),),  # dummy input
            )

    def test_vulkan_backend_arange_float(self):
        class ArangeModule(torch.nn.Module):
            def __init__(self, input):
                super().__init__()
                self.input = input

            def forward(self, x):
                return torch.arange(*self.input)

        inputs = [
            [1.5],
            [-3, 5.0],
            [1.0, 11, 2],
            [12, 1, -2.0],
        ]
        for i in inputs:
            self.lower_module_and_test_output(
                ArangeModule(i),
                (torch.randn(size=(1,), dtype=torch.float32),),  # dummy input
            )

    def test_vulkan_backend_arange_int64(self):
        class ArangeModule(torch.nn.Module):
            def __init__(self, input):
                super().__init__()
                self.input = input

            def forward(self, x):
                return torch.arange(*self.input)

        inputs = [
            [1],
            [-3, 5],
            [1, 11, 2],
            [12, 1, -2],
            [1.5],
            [-3, 5.0],
            [1.0, 11, 2],
            [12, 1, -2.0],
        ]
        for i in inputs:
            self.lower_module_and_test_output(
                ArangeModule(i),
                (torch.randn(size=(1,), dtype=torch.float32),),  # dummy input
            )
            self.lower_module_and_test_output(
                ArangeModule(i),
                (torch.randint(low=-100, high=100, size=(5, 5)),),  # dummy input
            )

    def test_vulkan_backend_embedding_1d(self):
        class EmbeddingModule(torch.nn.Module):
            def __init__(self, embedding):
                super().__init__()
                self.embedding = embedding

            def forward(self, x):
                return self.embedding(x)

        self.lower_module_and_test_output(
            EmbeddingModule(torch.nn.Embedding(5, 4)),
            (torch.tensor([0, 1, 0, 4, 2, 0]),),
        )

    def test_vulkan_backend_embedding_2d(self):
        class EmbeddingModule(torch.nn.Module):
            def __init__(self, embedding):
                super().__init__()
                self.embedding = embedding

            def forward(self, x):
                return self.embedding(x)

        self.lower_module_and_test_output(
            EmbeddingModule(torch.nn.Embedding(5, 4)),
            (torch.tensor([[0, 1, 0], [4, 2, 0]]),),
        )

    def test_vulkan_backend_embedding_large_vocab(self):
        # Past 16384 entries the output of the embedding is laid out as a height
        # packed texture, so each texel holds 4 different weight rows instead of
        # 4 elements of the same row. See #22333.
        class EmbeddingModule(torch.nn.Module):
            def __init__(self, embedding):
                super().__init__()
                self.embedding = embedding

            def forward(self, x):
                return self.embedding(x)

        self.lower_module_and_test_output(
            EmbeddingModule(torch.nn.Embedding(16385, 4)),
            (torch.tensor([[0, 1, 16384], [7, 16000, 12345]]),),
        )

    def test_vulkan_backend_embedding_3d(self):
        class EmbeddingModule(torch.nn.Module):
            def __init__(self, embedding):
                super().__init__()
                self.embedding = embedding

            def forward(self, x):
                return self.embedding(x)

        self.lower_module_and_test_output(
            EmbeddingModule(torch.nn.Embedding(5, 4)),
            (torch.tensor([[[0, 1], [0, 1]], [[4, 2], [3, 3]]]),),
        )

    # def test_vulkan_backend_conv_with_dim_order(self):
    #     class Conv2dSequential(torch.nn.Module):
    #         def __init__(self, bias=True, channel_last=False):
    #             super().__init__()
    #             self.first = torch.nn.Conv2d(
    #                 in_channels=1,
    #                 out_channels=3,
    #                 kernel_size=(3, 3),
    #                 padding=1,
    #                 bias=bias,
    #             )
    #             self.second = torch.nn.Conv2d(
    #                 in_channels=3,
    #                 out_channels=2,
    #                 kernel_size=(3, 3),
    #                 padding=1,
    #                 bias=bias,
    #             )

    #         def forward(self, x):
    #             x = x.to(memory_format=torch.channels_last)
    #             return self.second(self.first(x))

    #     self.lower_module_and_test_output(
    #         Conv2dSequential(),
    #         (torch.rand(size=[1, 1, 3, 3]),),
    #
    #     )

    def test_vulkan_backend_flip(self):
        class FlipModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.flip(x, [0, 1, 2, 3])

        self.lower_module_and_test_output(
            FlipModule(),
            (torch.arange(48).reshape(2, 3, 4, 2),),
        )

    def test_vulkan_backend_conv_with_clamp(self):
        class ConvWithClampModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.randn(6, 8, 3, 3)
                self.bias = torch.randn(8)
                self.stride = (1, 2)
                self.padding = (2, 3)
                self.dilation = (1, 1)
                self.transposed = True
                self.output_padding = (0, 1)
                self.groups = 1
                self.output_min = 0
                self.output_max = 10

            def forward(self, x):
                return torch.ops.et_vk.conv_with_clamp(
                    x,
                    self.weight,
                    self.bias,
                    self.stride,
                    self.padding,
                    self.dilation,
                    self.transposed,
                    self.output_padding,
                    self.groups,
                    self.output_min,
                    self.output_max,
                )

        self.lower_module_and_test_output(
            ConvWithClampModule(),
            (torch.randn(size=(1, 6, 40, 50), dtype=torch.float32),),
        )

    def test_vulkan_backend_conv2d_with_epilogue(self):
        class ResidualConvModule(torch.nn.Module):
            def __init__(self, conv, activation):
                super().__init__()
                self.conv = conv
                self.scale = torch.nn.Parameter(torch.randn(1, conv.out_channels, 1, 1))
                self.activation = activation

            def forward(self, x):
                return self.activation(self.conv(x) + x * self.scale)

        # Direct, pointwise, depthwise, im2col and transposed convolutions.
        for conv, activation, size in (
            (torch.nn.Conv2d(16, 16, 3, padding=1), torch.nn.Identity(), 40),
            (torch.nn.Conv2d(16, 16, 1), torch.nn.ReLU(), 40),
            (
                torch.nn.Conv2d(16, 16, 3, padding=1, groups=16),
                torch.nn.LeakyReLU(0.2),
                40,
            ),
            (torch.nn.Conv2d(128, 128, 3, padding=1), torch.nn.ReLU(), 12),
            (
                torch.nn.ConvTranspose2d(16, 16, 3, padding=1),
                torch.nn.Hardtanh(-1.0, 2.0),
                20,
            ),
        ):
            with self.subTest(conv=conv):
                self.lower_module_and_test_output(
                    ResidualConvModule(conv, activation),
                    (torch.randn(size=(1, conv.in_channels, size, size)),),
                )

    def test_vulkan_backend_conv2d_with_epilogue_residual_ops(self):
        class ResidualOpModule(torch.nn.Module):
            def __init__(self, residual_op):
                super().__init__()
                self.conv = torch.nn.Conv2d(16, 16, 3, padding=1)
                self.scale = torch.nn.Parameter(torch.randn(16, 1, 1))
                self.residual_op = residual_op

            def forward(self, x):
                return torch.relu(self.residual_op(self.conv(x), x * self.scale))

        for name, residual_op in (
            ("sub", lambda y, r: torch.sub(y, r, alpha=0.5)),
            ("add", lambda y, r: torch.add(y, r, alpha=2.0)),
            ("mul", lambda y, r: r * y),
        ):
            with self.subTest(residual_op=name):
                self.lower_module_and_test_output(
                    ResidualOpModule(residual_op), (torch.randn(1, 16, 20, 20),)
                )

    def test_vulkan_backend_conv2d_with_epilogue_activation_only(self):
        class ClampConvModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(16, 16, 3, padding=1)

            def forward(self, x):
                return torch.clamp(self.conv(x), min=0.0)

        for module in (
            torch.nn.Sequential(torch.nn.Conv2d(16, 16, 1), torch.nn.ReLU()),
            torch.nn.Sequential(
                torch.nn.Conv2d(16, 16, 3, padding=1), torch.nn.LeakyReLU(0.2)
            ),
            ClampConvModule(),
        ):
            with self.subTest(module=module):
                self.lower_module_and_test_output(module, (torch.randn(1, 16, 20, 20),))

    def test_vulkan_backend_conv2d_with_epilogue_constant_residual(self):
        class ConstantResidualModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(16, 16, 3, padding=1)
                self.residual = torch.nn.Parameter(torch.randn(1, 16, 20, 20))
                self.scale = torch.nn.Parameter(torch.randn(1, 16, 1, 1))

            def forward(self, x):
                return torch.relu(self.conv(x) + self.residual * self.scale)

        self.lower_module_and_test_output(
            ConstantResidualModule(), (torch.randn(1, 16, 20, 20),)
        )

    def test_vulkan_backend_conv2d_with_epilogue_dynamic_shapes(self):
        class ResidualConvModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(16, 16, 3, padding=1)

            def forward(self, x):
                return torch.relu(self.conv(x) + x)

        height = Dim("height", min=4, max=32)
        self.lower_module_and_test_output(
            ResidualConvModule(),
            (torch.randn(1, 16, 24, 20),),
            dynamic_shapes={"x": {2: height}},
            test_inputs=[(torch.randn(1, 16, 9, 20),), (torch.randn(1, 16, 32, 20),)],
        )

    def test_vulkan_backend_div_with_padding_nan_propagation(self):
        """
        Test division operations with non-multiple-of-4 channels followed by convolution.

        This test verifies the fix for NaN propagation in padding texels during division.
        When the packed dimension (channels=3) is not a multiple of 4, texture-backed
        tensors have padding elements in the last texel. Without proper masking, division
        operations produce NaN values (0/0) in padding regions that propagate through
        subsequent operations like convolution, corrupting results.

        This simulates a common real-world pattern: per-channel image normalization
        (subtract mean, divide by std) followed by convolution.
        """

        class NormalizationConvModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Per-channel mean and std for normalization (shape: [1, 3, 1, 1])
                self.mean = torch.tensor([[[[0.485]], [[0.456]], [[0.406]]]])
                self.std = torch.tensor([[[[0.229]], [[0.224]], [[0.215]]]])

                # Conv2d layer to process normalized image
                self.conv = torch.nn.Conv2d(
                    in_channels=3,  # Non-multiple-of-4 to trigger padding
                    out_channels=16,
                    kernel_size=3,
                    padding=1,
                    stride=1,
                    bias=True,
                )

            def forward(self, x):
                # Simulate image normalization: (x - mean) / std
                # This is where NaN could appear in padding texels without the fix
                x = x - self.mean
                x = x / self.std
                # Convolution operation that would be corrupted by NaN propagation
                x = self.conv(x)
                return x

        module = NormalizationConvModule()
        # Use a typical image tensor size [batch=1, channels=3, height=256, width=256]
        sample_inputs = (torch.randn(size=(1, 3, 256, 256), dtype=torch.float32),)

        self.lower_module_and_test_output(module, sample_inputs)

    def test_vulkan_backend_warp(self):
        class WarpModule(torch.nn.Module):
            def forward(self, x, flow):
                return torch.ops.et_vk.warp(x, flow)

        # A 1-pixel-wide input has no extent to scale the flow by.
        for hw in ((16, 24), (8, 1)):
            with self.subTest(hw=hw):
                self.lower_module_and_test_output(
                    WarpModule(),
                    (
                        torch.randn(size=[1, 8, *hw]),
                        torch.randn(size=[1, 2, *hw]),
                    ),
                )

    def test_vulkan_backend_warp_dynamic_shapes(self):
        class WarpModule(torch.nn.Module):
            def forward(self, x, flow):
                return torch.ops.et_vk.warp(x, flow)

        h = Dim("h", min=4, max=32)
        w = Dim("w", min=4, max=32)
        self.lower_module_and_test_output(
            WarpModule(),
            (torch.randn(1, 8, 16, 24), torch.randn(1, 2, 16, 24)),
            dynamic_shapes={"x": {2: h, 3: w}, "flow": {2: h, 3: w}},
            test_inputs=[
                (torch.randn(1, 8, 32, 30), torch.randn(1, 2, 32, 30)),
                (torch.randn(1, 8, 6, 10), torch.randn(1, 2, 6, 10)),
            ],
        )

    def _assert_rejected_and_fails_at_load(self, model, sample_inputs):
        # The et_vk ops have no CPU kernel, so a node the partitioner rejects
        # makes the program fail to load instead of falling back to CPU.
        et_program = lower_module(model, sample_inputs).to_executorch()
        self.check_no_delegation(et_program)
        with self.assertRaises(RuntimeError):
            _load_for_executorch_from_buffer(et_program.buffer).run_method(
                "forward", sample_inputs
            )

    def test_vulkan_backend_warp_broadcast_flow_not_delegated(self):
        class WarpModule(torch.nn.Module):
            def forward(self, x, flow):
                return torch.ops.et_vk.warp(x, flow)

        self._assert_rejected_and_fails_at_load(
            WarpModule(),
            (torch.randn(size=[1, 8, 16, 24]), torch.randn(size=[1, 2, 1, 1])),
        )

    class WarpBlendModule(torch.nn.Module):
        def forward(self, img0, img1, flow, mask):
            return torch.ops.et_vk.warp_blend(img0, img1, flow, mask)

    @staticmethod
    def _warp_blend_inputs(img_shape, flow_hw, mask_shape=None):
        # img0/img1 in [0, 1]: warp_blend clamps its output to that range, so
        # out-of-range inputs would make the comparison test the clamp instead
        # of the warp + blend math.
        n = img_shape[0]
        return (
            torch.rand(size=img_shape),
            torch.rand(size=img_shape),
            torch.randn(size=[n, 4, *flow_hw]),
            torch.randn(size=mask_shape or [n, 1, *flow_hw]),
        )

    def test_vulkan_backend_warp_blend(self):
        # Same-size flow/mask make the in-shader upsample the identity; half-size
        # ones exercise the upsample and the per-axis displacement rescale.
        for flow_hw in ((16, 24), (8, 12)):
            with self.subTest(flow_hw=flow_hw):
                self.lower_module_and_test_output(
                    self.WarpBlendModule(),
                    self._warp_blend_inputs([1, 3, 16, 24], flow_hw),
                )

    def test_vulkan_backend_warp_blend_dynamic_shapes(self):
        h = Dim("h", min=2, max=16)
        w = Dim("w", min=2, max=16)
        img_dims = {2: 2 * h, 3: 2 * w}
        flow_dims = {2: h, 3: w}
        self.lower_module_and_test_output(
            self.WarpBlendModule(),
            self._warp_blend_inputs([1, 3, 16, 24], (8, 12)),
            dynamic_shapes={
                "img0": img_dims,
                "img1": img_dims,
                "flow": flow_dims,
                "mask": flow_dims,
            },
            test_inputs=[
                self._warp_blend_inputs([1, 3, 32, 30], (16, 15)),
                self._warp_blend_inputs([1, 3, 6, 10], (3, 5)),
            ],
        )

    def test_vulkan_backend_warp_blend_broadcast_mask_not_delegated(self):
        # The reference broadcasts the mask over channels and batch; the shader
        # reads channel 0 of batch n.
        for img_shape, mask_shape in (
            ([1, 3, 16, 24], [1, 3, 8, 12]),
            ([2, 3, 16, 24], [1, 1, 8, 12]),
        ):
            with self.subTest(img_shape=img_shape, mask_shape=mask_shape):
                self._assert_rejected_and_fails_at_load(
                    self.WarpBlendModule(),
                    self._warp_blend_inputs(img_shape, (8, 12), mask_shape),
                )

    def test_vulkan_backend_force_fp16_folds_boundary_casts(self):
        # fp16 at the method boundary around an fp32 graph: under force_fp16 the
        # casts copy identical data and are removed; the output must still be
        # fp16 and match.
        class HalfIOModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(8, 8, 3, 1, 1)

            def forward(self, x):
                return torch.nn.functional.relu(self.conv(x.float())).half()

        self.lower_module_and_test_output(
            HalfIOModule(),
            (torch.randn(size=[1, 8, 16, 24]).half(),),
            atol=2e-2,
            compile_options={"force_fp16": True},
        )

    def test_vulkan_backend_grid_priors(self):
        class GridPriorsModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.ops.et_vk.grid_priors(
                    x,
                    stride=8,
                    offset=0.5,
                )

        self.lower_module_and_test_output(
            GridPriorsModule(),
            (torch.rand(size=[1, 5, 2, 3]),),
        )

    def test_vulkan_backend_large_linear_layer(self):
        class LinearModel(torch.nn.Module):
            def __init__(self, large_out_channels: int) -> None:
                super(LinearModel, self).__init__()
                self.fc0 = torch.nn.Linear(1024, 128)
                self.fc1 = torch.nn.Linear(128, large_out_channels)

            def forward(self, x: torch.Tensor):
                x = self.fc0(x)
                out = self.fc1(x)
                return out

        large_out_channels = 2**16

        self.lower_module_and_test_output(
            LinearModel(large_out_channels),
            (torch.ones(1024),),
        )

    def test_vulkan_backend_sym_size_int(self):
        """
        Test the sym_size.int operator with a model that:
        1. Takes an input tensor with shape [1, M, K]
        2. Reshapes it to [M, K]
        3. Applies a linear layer
        4. Reshapes the output back to [1, M, N]
        """
        K = 64  # Input feature dimension
        N = 32  # Output feature dimension

        class SymSizeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(K, N)

            def forward(self, x):
                M = x.size(1)

                reshaped = torch.reshape(x, [M, K])
                output = self.linear(reshaped)
                return torch.reshape(output, [1, M, N])

        sample_inputs = (torch.randn(1, 64, K),)

        batch = Dim("batch", min=1, max=128)
        dynamic_shapes = {"x": {1: batch}}

        test_inputs = [
            (torch.randn(1, 32, K),),
            (torch.randn(1, 96, K),),
            (torch.randn(1, 128, K),),
        ]

        self.lower_module_and_test_output(
            SymSizeModel(),
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
        )

    def test_select_last_height_dynamic_shapes(self):
        """
        Test selecting the last element along the height dimension with dynamic shapes.
        The height dimension (dim=1) is variable.
        """

        class SelectLastHeightModule(torch.nn.Module):
            """
            Module that selects the last element along the height dimension (dim=1) of a 3D tensor.
            This is equivalent to the operation: x[:, -1, :]
            """

            def __init__(self):
                super().__init__()

            def forward(self, x):
                # Select the last element along dimension 1 (height)
                return x[:, -1, :]

        # Create the module
        module = SelectLastHeightModule()

        # Create sample inputs with a specific shape
        # Shape: [batch_size, height, width]
        sample_inputs = (torch.arange(1, 61).reshape(2, 10, 3).float(),)

        # Define dynamic shapes for the height dimension
        height = Dim("height", min=1, max=10)
        dynamic_shapes = {"x": {1: height}}

        # Create test inputs with different heights
        test_inputs = [
            (torch.arange(1, 7).reshape(2, 1, 3).float(),),  # Minimum height
            (torch.arange(1, 19).reshape(2, 3, 3).float(),),  # Small height
            (torch.arange(1, 43).reshape(2, 7, 3).float(),),  # Medium height
            (torch.arange(1, 31).reshape(2, 5, 3).float(),),  # Maximum height
        ]

        # Use the testing infrastructure from TestVulkanBackend
        test_backend = TestVulkanBackend()
        test_backend.lower_module_and_test_output(
            module,
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
        )

    def test_vulkan_backend_group_norm(self):
        class ConvGroupNormModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Conv2d: 3 input channels -> 16 output channels
                self.conv = torch.nn.Conv2d(
                    in_channels=3,
                    out_channels=16,
                    kernel_size=3,
                    padding=1,
                    bias=True,
                )
                # GroupNorm: 4 groups for 16 channels (16 % 4 == 0)
                self.group_norm = torch.nn.GroupNorm(
                    num_groups=4,
                    num_channels=16,
                    eps=1e-5,
                    affine=True,
                )

            def forward(self, x):
                x = self.conv(x)
                x = self.group_norm(x)
                return x

        # Create sample inputs: [batch, channels, height, width]
        sample_inputs = (torch.randn(size=(1, 3, 32, 32), dtype=torch.float32),)

        # Test with static shapes first
        self.lower_module_and_test_output(
            ConvGroupNormModule(),
            sample_inputs,
        )

    def test_vulkan_backend_instance_norm(self):
        # ReplaceInstanceNormPass rewrites a batch-1 instance norm with constant
        # affine args into group norm with one group per channel.
        class ConvInstanceNormModule(torch.nn.Module):
            def __init__(self, channels):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, channels, kernel_size=3, padding=1)
                self.norm = torch.nn.InstanceNorm2d(channels, affine=True)
                torch.nn.init.normal_(self.norm.weight)
                torch.nn.init.normal_(self.norm.bias)

            def forward(self, x):
                return torch.relu(self.norm(self.conv(x)))

        for channels in (16, 13):
            with self.subTest(channels=channels):
                model = ConvInstanceNormModule(channels)
                sample_inputs = (torch.randn(1, 3, 32, 32),)
                edge_program = lower_module(model.eval(), sample_inputs)
                self.assertEqual(
                    [
                        node.target
                        for node in edge_program.exported_program().graph.nodes
                        if node.op == "call_function"
                        and node.target != operator.getitem
                    ],
                    [torch.ops.higher_order.executorch_call_delegate],
                )
                self.lower_module_and_test_output(model, sample_inputs)

    def test_vulkan_backend_instance_norm_large_offset(self):
        # A mean far from zero relative to the standard deviation. Computing the
        # variance as E[x^2] - E[x]^2 in fp32 rounds it to zero or below here.
        class InstanceNormModule(torch.nn.Module):
            def __init__(self, channels):
                super().__init__()
                self.norm = torch.nn.InstanceNorm2d(channels, affine=True)

            def forward(self, x):
                return self.norm(x)

        cases = [
            # Unit weight and zero bias: [8192, 8193] has a variance of 0.25, so it
            # normalizes to about +-1.
            ("two_values", InstanceNormModule(1), torch.tensor([[[[8192.0, 8193.0]]]])),
            ("offset_1000", InstanceNormModule(8), 1000 + torch.rand(1, 8, 16, 16)),
        ]
        for name, model, x in cases:
            with self.subTest(name):
                self.lower_module_and_test_output(
                    model.eval(), (x,), atol=2e-3, rtol=1e-3
                )

    def test_vulkan_backend_instance_norm_not_rewritable(self):
        # Group norm prepacks its affine args, so an instance norm whose affine
        # args are not constants by the time group norm sees them must stay on
        # the CPU: a batch above 1 repeats them at runtime, and model inputs are
        # not constants at all.
        class InstanceNormModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.InstanceNorm2d(8, affine=True)

            def forward(self, x):
                return torch.relu(self.norm(x + 1.0))

        class InputAffineModule(torch.nn.Module):
            def forward(self, x, weight, bias):
                return torch.relu(F.instance_norm(x + 1.0, weight=weight, bias=bias))

        # The repeats of the affine args are delegated while the norm is not, so
        # these also check that the delegate still computes them.
        class InstanceNorm1dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(8, 8, 3, padding=1)
                self.norm = torch.nn.InstanceNorm1d(8, affine=True)
                torch.nn.init.normal_(self.norm.weight)
                torch.nn.init.normal_(self.norm.bias)

            def forward(self, x):
                return torch.relu(self.norm(self.conv(x)))

        class ComputedWeightModule(InstanceNormModule):
            def forward(self, x):
                weight = self.norm.weight * 2
                return F.instance_norm(x + 1.0, weight=weight, bias=self.norm.bias)

        cases = [
            ("batch_2", InstanceNormModule(), (torch.randn(2, 8, 5, 6),)),
            (
                "input_affine",
                InputAffineModule(),
                (torch.randn(1, 8, 5, 6), torch.randn(8), torch.randn(8)),
            ),
            ("instance_norm_1d", InstanceNorm1dModule(), (torch.randn(1, 8, 20),)),
            ("computed_weight", ComputedWeightModule(), (torch.randn(1, 8, 5, 6),)),
        ]
        for name, model, sample_inputs in cases:
            with self.subTest(name):
                edge_program = lower_module(model.eval(), sample_inputs)
                targets = [
                    node.target
                    for node in edge_program.exported_program().graph.nodes
                    if node.op == "call_function"
                ]
                self.assertIn(
                    exir_ops.edge.aten._native_batch_norm_legit.no_stats, targets
                )
                self.assertIn(torch.ops.higher_order.executorch_call_delegate, targets)
                self.lower_module_and_test_output(model, sample_inputs)

    def test_vulkan_backend_group_norm_different_groups(self):
        class GroupNormModule(torch.nn.Module):
            def __init__(self, num_groups, num_channels):
                super().__init__()
                self.group_norm = torch.nn.GroupNorm(
                    num_groups=num_groups,
                    num_channels=num_channels,
                    eps=1e-5,
                    affine=True,
                )

            def forward(self, x):
                return self.group_norm(x)

        # Test different group configurations
        test_configs = [
            (2, 8),  # 2 groups, 8 channels
            (4, 16),  # 4 groups, 16 channels
            (8, 32),  # 8 groups, 32 channels
        ]

        for num_groups, num_channels in test_configs:
            with self.subTest(num_groups=num_groups, num_channels=num_channels):
                sample_inputs = (
                    torch.randn(size=(2, num_channels, 16, 16), dtype=torch.float32),
                )

                self.lower_module_and_test_output(
                    GroupNormModule(num_groups, num_channels),
                    sample_inputs,
                )

    def test_vulkan_backend_different_required_reprs(self):
        class ComplexModule(torch.nn.Module):
            """
            This Module tests the tag memory metadata pass. The first few ops executed
            are binary ops, which don't require any specific representation for input
            and output tensors.

            This is followed by a linear layer, which requires the input tensor to be
            width packed.

            Three linear layer outputs are then concatenated, and the result is passed
            to a convolution layer which requires channels packing. Finally, group norm
            is called and the output is postprocessed by a binary op before returning.

            In addition to requiring memory layout transitions between the linear and
            conv stages, the module also contains ops which have "non-standard"
            torch.fx.Nodes; cat will contain an argument node that is a list of nodes,
            and group norm's node will be associated with multiple output tensors.
            """

            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)
                self.conv = torch.nn.Conv2d(
                    in_channels=3,  # Assuming concatenation triples the channels
                    out_channels=16,
                    kernel_size=3,
                    padding=1,
                )
                self.group_norm = torch.nn.GroupNorm(num_groups=4, num_channels=16)

            def forward(self, x, a, b, c, d):
                w = a + b
                y = a + c
                z = a + d

                b1 = x + y
                b2 = x + z
                b3 = x + w

                l1 = self.linear(b1).unsqueeze(0)
                l2 = self.linear(b2).unsqueeze(0)
                l3 = self.linear(b3).unsqueeze(0)

                concat = torch.cat([l1, l2, l3], dim=0)  # Concatenate along channels
                conv = self.conv(concat + a)
                g = self.group_norm(conv.unsqueeze(0))
                return g + x

        complex_module = ComplexModule()
        sample_inputs = (
            torch.rand(size=(10, 10), dtype=torch.float32),  # x
            torch.rand(size=(10, 10), dtype=torch.float32),  # a
            torch.rand(size=(10, 10), dtype=torch.float32),  # b
            torch.rand(size=(10, 10), dtype=torch.float32),  # c
            torch.rand(size=(10, 10), dtype=torch.float32),  # d
        )

        self.lower_module_and_test_output(complex_module, sample_inputs)

    def test_vulkan_backend_cat_different_reprs(self):
        class CustomComplexModule(torch.nn.Module):
            """
            This test validates that the memory metadata tagging pass can handle
            transitioning arguments to the cat operator. Linear layers require width
            packing, while conv layers require channels packing. Before executing the
            cat operator, all input tensors should use the same representation.
            """

            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)
                self.conv = torch.nn.Conv2d(
                    in_channels=4,  # Assuming input b has 3 channels
                    out_channels=8,
                    kernel_size=3,
                    padding=1,
                )

            def forward(self, a, b):
                x1 = self.linear1(a).unsqueeze(0)
                x2 = self.linear2(a).unsqueeze(0)
                y = self.conv(b)
                return torch.cat([x1, x2, y], dim=0)

        custom_complex_module = CustomComplexModule()
        sample_inputs = (
            torch.rand(size=(10, 10), dtype=torch.float32),  # a
            torch.rand(size=(4, 10, 10), dtype=torch.float32),  # b
        )

        self.lower_module_and_test_output(custom_complex_module, sample_inputs)

    def test_vulkan_backend_cat_width_dynamic_shapes(self):
        class CatWidthModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x1, x2, x3, x4, x5, x6):
                return torch.cat([x1, x2, x3, x4, x5, x6], dim=3)

        cat_width_module = CatWidthModule()

        # Create 6 tensors with different widths but same batch, channel, and height dimensions
        sample_inputs = (
            torch.randn(size=(2, 3, 4, 5), dtype=torch.float32),  # width=5
            torch.randn(size=(2, 3, 4, 3), dtype=torch.float32),  # width=3
            torch.randn(size=(2, 3, 4, 7), dtype=torch.float32),  # width=7
            torch.randn(size=(2, 3, 4, 2), dtype=torch.float32),  # width=2
            torch.randn(size=(2, 3, 4, 4), dtype=torch.float32),  # width=4
            torch.randn(size=(2, 3, 4, 6), dtype=torch.float32),  # width=6
        )

        # Define dynamic shapes for the width dimension (dim=3) for each input
        width1 = Dim("width1", min=1, max=10)
        width2 = Dim("width2", min=1, max=10)
        width3 = Dim("width3", min=1, max=10)
        width4 = Dim("width4", min=1, max=10)
        width5 = Dim("width5", min=1, max=10)
        width6 = Dim("width6", min=1, max=10)

        dynamic_shapes = {
            "x1": {3: width1},
            "x2": {3: width2},
            "x3": {3: width3},
            "x4": {3: width4},
            "x5": {3: width5},
            "x6": {3: width6},
        }

        # Create test inputs with different width combinations
        test_inputs = [
            (
                torch.randn(2, 3, 4, 2),  # width=2
                torch.randn(2, 3, 4, 1),  # width=1
                torch.randn(2, 3, 4, 3),  # width=3
                torch.randn(2, 3, 4, 1),  # width=1
                torch.randn(2, 3, 4, 2),  # width=2
                torch.randn(2, 3, 4, 4),  # width=4
            ),
            (
                torch.randn(2, 3, 4, 8),  # width=8
                torch.randn(2, 3, 4, 2),  # width=2
                torch.randn(2, 3, 4, 1),  # width=1
                torch.randn(2, 3, 4, 3),  # width=3
                torch.randn(2, 3, 4, 5),  # width=5
                torch.randn(2, 3, 4, 1),  # width=1
            ),
            (
                torch.randn(2, 3, 4, 1),  # width=1
                torch.randn(2, 3, 4, 9),  # width=9
                torch.randn(2, 3, 4, 2),  # width=2
                torch.randn(2, 3, 4, 4),  # width=4
                torch.randn(2, 3, 4, 1),  # width=1
                torch.randn(2, 3, 4, 3),  # width=3
            ),
        ]

        self.lower_module_and_test_output(
            cat_width_module,
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
        )

    def test_vulkan_backend_cat_channels_dynamic_shapes(self):
        class CatChannelsModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x1, x2, x3, x4, x5, x6):
                return torch.cat([x1, x2, x3, x4, x5, x6], dim=1)

        cat_channels_module = CatChannelsModule()

        # Create 6 tensors with different channel counts but same batch, height, and width dimensions
        sample_inputs = (
            torch.randn(size=(2, 8, 8, 6), dtype=torch.float32),  # channels=4
            torch.randn(size=(2, 8, 8, 6), dtype=torch.float32),  # channels=2
            torch.randn(size=(2, 8, 8, 6), dtype=torch.float32),  # channels=6
            torch.randn(size=(2, 8, 8, 6), dtype=torch.float32),  # channels=1
            torch.randn(size=(2, 8, 8, 6), dtype=torch.float32),  # channels=3
            torch.randn(size=(2, 8, 8, 6), dtype=torch.float32),  # channels=5
        )

        # Define dynamic shapes for the channels dimension (dim=1) for each input
        channels1 = Dim("channels1", min=1, max=8)
        channels2 = Dim("channels2", min=1, max=8)
        channels3 = Dim("channels3", min=1, max=8)
        channels4 = Dim("channels4", min=1, max=8)
        channels5 = Dim("channels5", min=1, max=8)
        channels6 = Dim("channels6", min=1, max=8)

        dynamic_shapes = {
            "x1": {1: channels1},
            "x2": {1: channels2},
            "x3": {1: channels3},
            "x4": {1: channels4},
            "x5": {1: channels5},
            "x6": {1: channels6},
        }

        # Create test inputs with different channel combinations
        test_inputs = [
            (
                torch.randn(2, 1, 8, 6),  # channels=1
                torch.randn(2, 2, 8, 6),  # channels=2
                torch.randn(2, 1, 8, 6),  # channels=1
                torch.randn(2, 3, 8, 6),  # channels=3
                torch.randn(2, 1, 8, 6),  # channels=1
                torch.randn(2, 2, 8, 6),  # channels=2
            ),
            (
                torch.randn(2, 6, 8, 6),  # channels=6
                torch.randn(2, 1, 8, 6),  # channels=1
                torch.randn(2, 3, 8, 6),  # channels=3
                torch.randn(2, 2, 8, 6),  # channels=2
                torch.randn(2, 4, 8, 6),  # channels=4
                torch.randn(2, 1, 8, 6),  # channels=1
            ),
            (
                torch.randn(2, 2, 8, 6),  # channels=2
                torch.randn(2, 7, 8, 6),  # channels=7
                torch.randn(2, 1, 8, 6),  # channels=1
                torch.randn(2, 1, 8, 6),  # channels=1
                torch.randn(2, 3, 8, 6),  # channels=3
                torch.randn(2, 2, 8, 6),  # channels=2
            ),
        ]

        self.lower_module_and_test_output(
            cat_channels_module,
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            test_inputs=test_inputs,
        )

    def test_vulkan_backend_high_dimensional_tensors(self):
        class HighDimTensorModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                # Unsqueeze inputs twice to create 5-dim tensors
                x_5d = torch.unsqueeze(torch.unsqueeze(x, 0), 0)
                y_5d = torch.unsqueeze(torch.unsqueeze(y, 0), 0)
                # Add tensors together
                result = x_5d + y_5d
                return result

        high_dim_module = HighDimTensorModule()
        # Create 2 4-dim inputs
        sample_inputs = (
            torch.rand(size=(2, 3, 4, 5), dtype=torch.float32),
            torch.rand(size=(2, 3, 4, 5), dtype=torch.float32),
        )

        self.lower_module_and_test_output(high_dim_module, sample_inputs)

    def test_vulkan_backend_high_dimensional_constant(self):
        class HighDimConstantModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("c", torch.rand(1, 2, 3, 4, 5))

            def forward(self, x):
                return x * self.c

        sample_inputs = (torch.rand(size=(1, 2, 3, 4, 5), dtype=torch.float32),)

        self.lower_module_and_test_output(HighDimConstantModule(), sample_inputs)

    def test_vulkan_backend_torchao_wo_quantized_linear(self):
        in_features = 1024
        out_features = 512
        bias = False
        group_size = 64
        weight_bits = 4

        class TorchAOQuantizedLinearModule(torch.nn.Module):
            def __init__(
                self,
                in_features: int,
                out_features: int,
                bias: bool = False,
                group_size: int = 64,
                weight_bits: int = 4,
            ):
                super().__init__()
                self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
                self.group_size = group_size
                self.weight_bits = weight_bits

                if self.weight_bits == 4:
                    self.weight_dtype = torch.int4
                else:
                    self.weight_dtype = torch.int8

                self.quant_granularity = PerGroup(self.group_size)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.linear(x)

            def apply_quantization(self):
                """Apply TorchAO weight-only quantization to the linear layer."""
                q_config = IntxWeightOnlyConfig(
                    weight_dtype=self.weight_dtype,
                    granularity=self.quant_granularity,
                )
                quantize_(self, q_config)
                unwrap_tensor_subclass(self)
                return self

        # Test with GEMV pattern (batch_size=1, seq_len=1)
        quantized_linear_module = TorchAOQuantizedLinearModule(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            group_size=group_size,
            weight_bits=weight_bits,
        )

        # Apply quantization
        quantized_linear_module = quantized_linear_module.apply_quantization()

        # Test with 2D input (GEMV pattern)
        sample_inputs = (torch.randn(size=(1, in_features), dtype=torch.float32),)

        # Use higher tolerance since quantization introduces some error
        self.lower_module_and_test_output(
            quantized_linear_module, sample_inputs, atol=1e-2, rtol=1e-2
        )

        # Test with GEMM pattern (batch_size > 1)
        quantized_linear_module_gemm = TorchAOQuantizedLinearModule(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            group_size=group_size,
            weight_bits=weight_bits,
        )

        # Apply quantization
        quantized_linear_module_gemm = quantized_linear_module_gemm.apply_quantization()

        # Test with 3D input (GEMM pattern)
        sample_inputs_gemm = (
            torch.randn(size=(1, 248, in_features), dtype=torch.float32),
        )

        # Use higher tolerance since quantization introduces some error
        self.lower_module_and_test_output(
            quantized_linear_module_gemm, sample_inputs_gemm, atol=1e-2, rtol=1e-2
        )

    def test_vulkan_backend_pt2e_quantized_linear_without_downcasting(self):
        torch.manual_seed(0)
        sample_inputs = (torch.randn(4, 64),)
        quantizer = VulkanQuantizer().set_global(get_vulkan_quantization_config())
        model = prepare_pt2e(
            export(torch.nn.Linear(64, 32).eval(), sample_inputs, strict=True).module(),
            quantizer,
        )
        model(*sample_inputs)
        model = convert_pt2e(model)
        self.assertTrue(any(buffer.dtype == torch.int64 for buffer in model.buffers()))

        for downcast in (False, True):
            with self.subTest(downcast=downcast):
                edge = lower_module(
                    model,
                    sample_inputs,
                    compile_options={"downcast_64_bit": downcast},
                )
                self.assertEqual(
                    [
                        node.target
                        for node in edge.exported_program().graph.nodes
                        if node.op == "call_function"
                        and node.target != operator.getitem
                    ],
                    [torch.ops.higher_order.executorch_call_delegate],
                )
                program_buffer = edge.to_executorch().buffer
                module = _load_for_executorch_from_buffer(program_buffer)
                self.assert_outputs_equal(
                    module.run_method("forward", sample_inputs),
                    model(*sample_inputs),
                    atol=1e-5,
                    rtol=1e-5,
                )

    @disable_test("Cannot run on swiftshader due to no integer dot product support")
    def test_vulkan_backend_xnnpack_pt2e_quantized_linear_sequence(self):
        """
        Test a sequence of linear layers quantized with XNNPACK quantization config.
        This test creates a module with multiple linear layers in sequence and applies
        XNNPACK symmetric quantization to test the quantized model execution.
        """

        import executorch.backends.vulkan.test.utils as test_utils

        class LinearSequenceModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(128, 64, bias=False)
                self.linear2 = torch.nn.Linear(64, 32, bias=False)
                self.linear3 = torch.nn.Linear(32, 16, bias=False)

                MAX = 0.75
                MIN = -0.25
                self.linear1.weight.data = test_utils.random_uniform_tensor(
                    self.linear1.weight.shape, MIN, MAX
                )
                self.linear2.weight.data = test_utils.random_uniform_tensor(
                    self.linear2.weight.shape, MIN, MAX
                )
                self.linear3.weight.data = test_utils.random_uniform_tensor(
                    self.linear3.weight.shape, MIN, MAX
                )

            def forward(self, x):
                x = self.linear1(x)
                x = self.linear2(x)
                x = self.linear3(x)
                return x

        # Create the module
        linear_sequence_module = LinearSequenceModule()

        M = 32
        # Create sample inputs
        sample_inputs = (
            (
                test_utils.random_uniform_tensor(
                    (M, linear_sequence_module.linear1.in_features),
                    -0.25,
                    0.75,
                )
            ),
        )

        # Create XNNPACK quantizer with symmetric quantization config
        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config(
            is_per_channel=True,
            is_dynamic=False,
        )
        quantizer.set_global(operator_config)

        # Test the quantized module using the existing quantize_and_lower_module function
        # Use higher tolerance since quantization introduces some error
        edge_program = quantize_and_lower_module(
            linear_sequence_module, sample_inputs, quantizer
        )

        et_program = edge_program.to_executorch()
        self.check_vk_delegation(et_program)

        self.run_delegated_model_and_check_output(
            et_program,
            linear_sequence_module,
            sample_inputs,
            atol=1e-2,
            rtol=1e-1,
        )

    @disable_test("Cannot run on swiftshader due to no integer dot product support")
    def test_vulkan_backend_xnnpack_pt2e_quantized_conv_sequence(self):
        """
        Test a sequence of convolution layers quantized with PT2E quantization.
        This test creates a module with multiple Conv2d layers in sequence and applies
        XNNPACK symmetric quantization to test the quantized model execution.
        Similar to the linear sequence test but using convolution layers.
        """

        import executorch.backends.vulkan.test.utils as test_utils

        class ConvSequenceModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(
                    in_channels=3,
                    out_channels=16,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                )
                self.conv2 = torch.nn.Conv2d(
                    in_channels=16,
                    out_channels=32,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                )
                self.conv3 = torch.nn.Conv2d(
                    in_channels=32,
                    out_channels=64,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                )

                MAX = 0.75
                MIN = -0.25
                self.conv1.weight.data = test_utils.random_uniform_tensor(
                    self.conv1.weight.shape, MIN, MAX
                )
                self.conv2.weight.data = test_utils.random_uniform_tensor(
                    self.conv2.weight.shape, MIN, MAX
                )
                self.conv3.weight.data = test_utils.random_uniform_tensor(
                    self.conv3.weight.shape, MIN, MAX
                )

            def forward(self, x):
                x = self.conv1(x)
                x = self.conv2(x)
                x = self.conv3(x)
                return x

        # Create the module
        conv_sequence_module = ConvSequenceModule()

        input_tensor = test_utils.random_uniform_tensor(
            (1, 3, 32, 32),
            -0.25,
            0.75,
        )

        # Create sample inputs
        sample_inputs = (input_tensor,)

        # Create XNNPACK quantizer with symmetric quantization config
        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config(
            is_per_channel=True,
            is_dynamic=False,
        )
        quantizer.set_global(operator_config)

        # Test the quantized module using the existing quantize_and_lower_module function
        # Use higher tolerance since quantization introduces some error
        edge_program = quantize_and_lower_module(
            conv_sequence_module, sample_inputs, quantizer
        )

        et_program = edge_program.to_executorch()
        self.check_vk_delegation(et_program)

        self.run_delegated_model_and_check_output(
            et_program,
            conv_sequence_module,
            sample_inputs,
            atol=1e-2,
            rtol=1e-1,
        )

    def test_vulkan_backend_xnnpack_pt2e_quantized_conv_with_valid_padding(self):
        torch.manual_seed(0)
        sample_inputs = (torch.randn(1, 8, 9, 9),)
        quantizer = XNNPACKQuantizer()
        quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True))
        # The op for 1x1 convolutions ignores groups, so the second one must not load
        for groups, check in ((1, nullcontext()), (2, self.assertRaises(RuntimeError))):
            with self.subTest(groups=groups):
                module = torch.nn.Conv2d(8, 8, 1, padding="valid", groups=groups)
                edge = quantize_and_lower_module(module, sample_inputs, quantizer)
                program = edge.to_executorch()
                self.check_vk_delegation(program)
                with check:
                    self.run_delegated_model_and_check_output(
                        program, module, sample_inputs, atol=5e-2
                    )

    @disable_test("Cannot run on swiftshader due to no integer dot product support")
    def test_vulkan_backend_xnnpack_pt2e_quantized_conv_sequence_all_reduced(self):
        """
        Test a sequence of convolution layers quantized with PT2E quantization.
        This test creates a module with multiple Conv2d layers in sequence and applies
        XNNPACK symmetric quantization to test the quantized model execution.
        Similar to the linear sequence test but using convolution layers.
        """

        import executorch.backends.vulkan.test.utils as test_utils

        class ConvSequenceModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(
                    in_channels=3,
                    out_channels=32,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                )
                self.conv2 = torch.nn.Conv2d(
                    in_channels=32,
                    out_channels=1,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                )

                MAX = 0.75
                MIN = -0.25
                self.conv1.weight.data = test_utils.random_uniform_tensor(
                    self.conv1.weight.shape, MIN, MAX
                )
                self.conv2.weight.data = test_utils.random_uniform_tensor(
                    self.conv2.weight.shape, MIN, MAX
                )

            def forward(self, x):
                x = self.conv1(x)
                x = self.conv2(x)
                return x

        # Create the module
        conv_sequence_module = ConvSequenceModule()

        input_tensor = test_utils.random_uniform_tensor(
            (1, 3, 32, 32),
            -0.25,
            0.75,
        )

        # Create sample inputs
        sample_inputs = (input_tensor,)

        # Create XNNPACK quantizer with symmetric quantization config
        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config(
            is_per_channel=True,
            is_dynamic=False,
        )
        quantizer.set_global(operator_config)

        # Test the quantized module using the existing quantize_and_lower_module function
        # Use higher tolerance since quantization introduces some error
        edge_program = quantize_and_lower_module(
            conv_sequence_module, sample_inputs, quantizer
        )

        et_program = edge_program.to_executorch()
        self.check_vk_delegation(et_program)

        self.run_delegated_model_and_check_output(
            et_program,
            conv_sequence_module,
            sample_inputs,
            atol=1e-2,
            rtol=1e-1,
        )

    @disable_test("Cannot run on swiftshader due to no 8-bit int support")
    def test_vulkan_backend_torchao_8da4w_quantized_linear(self):
        """
        Test TorchAO 8da4w quantization (int8 dynamic activation + int4 weight) with Vulkan backend.
        This test uses the same quantization approach as the 8da4w qmode in quantize.py.
        """
        in_features = 1024
        out_features = 512
        bias = False
        group_size = 128

        class TorchAO8da4wQuantizedLinearModule(torch.nn.Module):
            def __init__(
                self,
                in_features: int,
                out_features: int,
                bias: bool = False,
                group_size: int = 128,
            ):
                super().__init__()
                self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
                self.group_size = group_size

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.linear(x)

            def apply_8da4w_quantization(self):
                """Apply TorchAO 8da4w quantization (int8 dynamic activation + int4 weight)."""
                from torchao.quantization import (
                    Int8DynamicActivationIntxWeightConfig,
                    quantize_,
                )
                from torchao.quantization.granularity import PerGroup
                from torchao.utils import unwrap_tensor_subclass

                quantize_(
                    self,
                    Int8DynamicActivationIntxWeightConfig(
                        weight_dtype=torch.int4, granularity=PerGroup(self.group_size)
                    ),
                )
                unwrap_tensor_subclass(self)
                return self

        # Test with GEMV pattern (batch_size=1, seq_len=1)
        quantized_linear_module = TorchAO8da4wQuantizedLinearModule(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            group_size=group_size,
        )

        # Apply 8da4w quantization
        quantized_linear_module = quantized_linear_module.apply_8da4w_quantization()

        # Test with 2D input (GEMV pattern)
        sample_inputs = (torch.randn(size=(1, in_features), dtype=torch.float32),)

        # Use higher tolerance since quantization introduces some error
        self.lower_module_and_test_output(
            quantized_linear_module, sample_inputs, atol=1e-2, rtol=1e-2
        )

        # Test with GEMM pattern (batch_size > 1)
        quantized_linear_module_gemm = TorchAO8da4wQuantizedLinearModule(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            group_size=group_size,
        )

        # Apply 8da4w quantization
        quantized_linear_module_gemm = (
            quantized_linear_module_gemm.apply_8da4w_quantization()
        )

        # Test with 3D input (GEMM pattern)
        sample_inputs_gemm = (
            torch.randn(size=(1, 248, in_features), dtype=torch.float32),
        )

        # Use higher tolerance since quantization introduces some error
        self.lower_module_and_test_output(
            quantized_linear_module_gemm, sample_inputs_gemm, atol=1e-2, rtol=1e-2
        )
