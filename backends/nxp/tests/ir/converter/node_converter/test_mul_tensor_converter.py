# Copyright 2025-2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np

# noinspection PyUnusedImports
import pytest
import torch
from executorch.backends.nxp.backend.ops_aliases import (
    ExecutorchDelegateCall,
    GetItem,
    MaxPool2DWithIndices,
    MulTensor,
)
from executorch.backends.nxp.tests.comparators.all_close_comparator import (
    AllCloseOutputComparator,
)

from executorch.backends.nxp.tests.dataset_creators.synthetic_creators import (
    RandomDatasetCreator,
)
from executorch.backends.nxp.tests.executorch_pipeline import (
    ModelInputSpec,
    to_quantized_edge_program,
)
from executorch.backends.nxp.tests.executors import graph_contains_any_of_ops
from executorch.backends.nxp.tests.graph_verifier import DetailedGraphVerifier
from executorch.backends.nxp.tests.nsys_testing import lower_run_compare
from executorch.backends.nxp.tests.simple_models import (
    MaxPoolMulTensorModule,
    MulTensorConstantModule,
    MulTensorModule,
)
from executorch.backends.nxp.tests.use_qat import *  # noqa F403


@pytest.fixture(autouse=True)
def reseed_model_per_test_run():
    torch.manual_seed(23)
    np.random.seed(23)


class TestMulTensor:
    @pytest.mark.parametrize(
        "x_input_shape",
        [
            pytest.param((1,), id="1D."),
            pytest.param((6, 8), id="2D."),
            pytest.param((1, 4, 8), id="3D."),
            pytest.param((1, 4, 8, 8), id="4D."),
            pytest.param((1, 4, 9, 11, 4), id="5D."),
        ],
    )
    def test__basic_nsys_inference(self, mocker, request, x_input_shape):
        x_input_spec = ModelInputSpec(x_input_shape)
        model = MulTensorModule()
        graph_verifier = DetailedGraphVerifier(
            mocker, expected_delegated_ops={MulTensor: 1}, expected_non_delegated_ops={}
        )

        # Quantize the dataset and allow a single bit error.
        lower_run_compare(
            model,
            [x_input_spec, x_input_spec],
            graph_verifier,
            request,
            dataset_creator=RandomDatasetCreator(low=-1.0, high=1.0),
            output_comparator=AllCloseOutputComparator(atol=1),
            remove_quant_io_ops=True,
        )

    @pytest.mark.parametrize(
        "x_input_shape",
        [
            pytest.param((1, 4, 8), id="3D."),
            pytest.param((1, 4, 8, 8), id="4D."),
        ],
    )
    def test__basic_nsys_inference_qat(self, mocker, request, x_input_shape):
        x_input_spec = ModelInputSpec(x_input_shape)
        model = MulTensorModule()
        graph_verifier = DetailedGraphVerifier(
            mocker, expected_delegated_ops={MulTensor: 1}, expected_non_delegated_ops={}
        )

        lower_run_compare(
            model,
            [x_input_spec, x_input_spec],
            graph_verifier,
            request,
            use_qat=True,
        )

    @pytest.mark.parametrize(
        "input_spec",
        [
            pytest.param(
                [ModelInputSpec((4, 6)), ModelInputSpec((1, 6))], id="2 inputs 2D."
            ),
            pytest.param(
                [ModelInputSpec((5, 3, 4)), ModelInputSpec((1, 3, 1))],
                id="2 inputs 3D.",
            ),
            pytest.param(
                [ModelInputSpec((4,)), ModelInputSpec((4, 4))], id="2 inputs 1D+2D."
            ),
            pytest.param(
                [ModelInputSpec((10,)), ModelInputSpec((1, 1))],
                id="2 inputs 1D + 2D, num_elems of input == num_elems of output",
            ),
        ],
    )
    def test__broadcast(self, input_spec, mocker, request):
        model = MulTensorModule()
        graph_verifier = DetailedGraphVerifier(
            mocker, expected_delegated_ops={MulTensor: 1}, expected_non_delegated_ops={}
        )

        # Quantize the dataset and allow a single bit error.
        lower_run_compare(
            model,
            input_spec,
            graph_verifier,
            request,
            dataset_creator=RandomDatasetCreator(low=-1.0, high=1.0),
            output_comparator=AllCloseOutputComparator(atol=1),
            remove_quant_io_ops=True,
        )

    @pytest.mark.parametrize(
        "input_spec",
        [
            pytest.param(
                [ModelInputSpec((4, 1)), ModelInputSpec((1, 6))], id="2 inputs 2D."
            ),
            pytest.param(
                [ModelInputSpec((1, 3, 4)), ModelInputSpec((5, 3, 1))],
                id="2 inputs 3D.",
            ),
            pytest.param(
                [ModelInputSpec((6, 4)), ModelInputSpec((6, 6, 1))],
                id="2 inputs 2D+3D.",
            ),
        ],
    )
    def test__broadcast_unsupported(self, input_spec):
        # Broadcast where at least one of the inputs is not equal to output is not supported
        model = MulTensorModule()

        delegated_ep = to_quantized_edge_program(model, input_spec).exported_program()

        # Make sure the `mul.Tensor` was NOT delegated.
        assert not graph_contains_any_of_ops(
            delegated_ep.graph, [ExecutorchDelegateCall]
        )
        assert graph_contains_any_of_ops(delegated_ep.graph, [MulTensor])

    @pytest.mark.parametrize(
        "input_spec",
        [
            pytest.param(
                ModelInputSpec((1, 4, 5, 5)),
                id="4D, product of dims is not a multiple of 8.",
            ),
        ],
    )
    def test__channels_first_input(self, mocker, request, input_spec):
        model = MaxPoolMulTensorModule()

        graph_verifier = DetailedGraphVerifier(
            mocker,
            expected_delegated_ops={MulTensor: 1, MaxPool2DWithIndices: 1, GetItem: 1},
            expected_non_delegated_ops={},
        )

        lower_run_compare(
            model,
            [input_spec, input_spec],
            graph_verifier,
            request,
        )

    @pytest.mark.parametrize(
        "input_spec",
        [
            pytest.param(
                [ModelInputSpec((1, 8, 7, 1)), ModelInputSpec((1, 8, 1, 1))],
                id="2 inputs 4D + 4D.",
            ),
            pytest.param(
                [ModelInputSpec((1, 8, 5, 5)), ModelInputSpec((1, 8, 5, 1))],
                id="2 inputs 4D + 4D same height.",
            ),
            pytest.param(
                [ModelInputSpec((1, 8, 5, 5)), ModelInputSpec((1, 1))],
                id="2 inputs 4D + 2D ones tensor.",
            ),
            pytest.param(
                [ModelInputSpec((1, 8, 8, 8)), ModelInputSpec((8, 8))],
                id="2 inputs 4D + 2D both dims 8.",
            ),
            pytest.param(
                [ModelInputSpec((1, 8, 5, 5)), ModelInputSpec((1, 5))],
                id="2 inputs 4D + 2D one dim 5.",
            ),
            pytest.param(
                [ModelInputSpec((1, 8, 12, 10)), ModelInputSpec((8, 1, 10))],
                id="2 inputs 4D + 3D channels dim 1.",
            ),
            pytest.param(
                [ModelInputSpec((1, 8, 4, 10)), ModelInputSpec((1, 4, 1))],
                id="2 inputs 4D + 3D channels dim 4.",
            ),
            pytest.param(
                [ModelInputSpec((1, 8, 25, 18)), ModelInputSpec((4, 1, 8, 25, 18))],
                id="2 inputs 4D + 5D.",
            ),
        ],
    )
    def test__broadcast__channels_first_input(self, mocker, request, input_spec):
        model = MaxPoolMulTensorModule()
        graph_verifier = DetailedGraphVerifier(
            mocker,
            expected_delegated_ops={MulTensor: 1, MaxPool2DWithIndices: 1, GetItem: 1},
            expected_non_delegated_ops={},
        )
        dataset_creator = RandomDatasetCreator(low=-1.0, high=1.0)

        # Quantize the dataset and allow a single bit error.
        remove_quant_io_ops = True
        comparator = AllCloseOutputComparator(atol=1)

        lower_run_compare(
            model,
            input_spec,
            graph_verifier,
            request,
            dataset_creator,
            comparator,
            remove_quant_io_ops=remove_quant_io_ops,
        )

    @pytest.mark.parametrize("constant_first", [False, True], ids=["x * c", "c * x"])
    @pytest.mark.parametrize(
        "x_shape, constant_shape",
        [
            pytest.param((4, 6), (1, 6), id="2D, constant (1, C)."),
            pytest.param((5, 3, 4), (1, 1, 4), id="3D, constant (1, 1, C)."),
            pytest.param((2, 3, 4, 8), (1,), id="4D, constant with 1 element."),
            pytest.param(
                (5, 3, 8),
                (1, 3, 1),
                id="3D, constant (1, C, 1) is not supported by Neutron, fixed qparams.",
            ),
            pytest.param(
                (5, 3, 8, 3),
                (1, 3, 1, 1),
                id="4D, constant (1, C, 1, 1) is not supported by Neutron, fixed qparams.",
            ),
        ],
    )
    def test__constant_operand(
        self, mocker, request, x_shape, constant_shape, constant_first
    ):
        # Only the constant is quantized symmetrically, so the producer of `x` keeps its quantization and no
        # requantization splits the delegated partition.
        model = MulTensorConstantModule(constant_shape, constant_first)
        graph_verifier = DetailedGraphVerifier(
            mocker, expected_delegated_ops={MulTensor: 1}, expected_non_delegated_ops={}
        )

        lower_run_compare(
            model,
            x_shape,
            graph_verifier,
            request,
            dataset_creator=RandomDatasetCreator(low=-1.0, high=1.0),
            output_comparator=AllCloseOutputComparator(atol=1),
            remove_quant_io_ops=True,
        )

    @pytest.mark.parametrize("constant_first", [False, True], ids=["x * c", "c * x"])
    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((6, 8), id="2D."),
            pytest.param((1, 4, 8, 8), id="4D."),
            pytest.param((1, 4, 9, 11, 4), id="5D."),
        ],
    )
    def test__constant_operand_same_shape(self, mocker, request, shape, constant_first):
        model = MulTensorConstantModule(shape, constant_first)
        graph_verifier = DetailedGraphVerifier(
            mocker, expected_delegated_ops={MulTensor: 1}, expected_non_delegated_ops={}
        )

        lower_run_compare(
            model,
            shape,
            graph_verifier,
            request,
            dataset_creator=RandomDatasetCreator(low=-1.0, high=1.0),
            output_comparator=AllCloseOutputComparator(atol=1),
            remove_quant_io_ops=True,
        )

    @pytest.mark.parametrize(
        "swap_inputs", [False, True], ids=["big, small", "small, big"]
    )
    @pytest.mark.parametrize(
        "big_shape, small_shape",
        [
            pytest.param((4, 6), (1, 6), id="2D."),
            pytest.param((5, 3, 4), (1, 3, 1), id="3D, small in the middle."),
            pytest.param((5, 3, 4), (1, 1, 4), id="3D, small at the end."),
            pytest.param((10,), (1, 1), id="1D + 2D, same number of elements."),
        ],
    )
    def test__broadcast_symmetric_input_is_the_smaller(
        self, mocker, request, big_shape, small_shape, swap_inputs
    ):
        input_spec = [ModelInputSpec(big_shape), ModelInputSpec(small_shape)]
        if swap_inputs:
            input_spec.reverse()
        graph_verifier = DetailedGraphVerifier(
            mocker, expected_delegated_ops={MulTensor: 1}, expected_non_delegated_ops={}
        )

        lower_run_compare(
            MulTensorModule(),
            input_spec,
            graph_verifier,
            request,
            dataset_creator=RandomDatasetCreator(low=-1.0, high=1.0),
            output_comparator=AllCloseOutputComparator(atol=1),
            remove_quant_io_ops=True,
        )
