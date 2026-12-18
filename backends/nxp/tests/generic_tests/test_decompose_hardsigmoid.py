# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np

# noinspection PyUnusedImports
import pytest
import torch
from executorch.backends.nxp.aten_passes.decompose_hardsigmoid import (
    DecomposeHardsigmoid,
)
from executorch.backends.nxp.aten_passes.neutron_aten_pass_manager import (
    NeutronAtenPassManager,
)
from executorch.backends.nxp.backend.ops_aliases import AddTensor, HardTanh, MulTensor
from executorch.backends.nxp.tests.comparators.all_close_comparator import (
    AllCloseOutputComparator,
)
from executorch.backends.nxp.tests.dataset_creators.synthetic_creators import (
    RandomDatasetCreator,
)
from executorch.backends.nxp.tests.executorch_pipeline import neutron_target_spec
from executorch.backends.nxp.tests.executors import graph_contains_any_of_ops
from executorch.backends.nxp.tests.graph_verifier import DetailedGraphVerifier
from executorch.backends.nxp.tests.nsys_testing import lower_run_compare
from executorch.backends.nxp.tests.simple_models import HardsigmoidModule

# The `hardtanh` clamps `x + 3` to <0, 6>, so the input data must exceed both sides of <-3, 3>.
DATA_LOW = -6.0
DATA_HIGH = 6.0

HARDSIGMOID_TARGETS = [
    torch.ops.aten.hardsigmoid.default,
    torch.ops.aten.hardsigmoid_.default,
]


@pytest.fixture(autouse=True)
def reseed_model_per_test_run():
    torch.manual_seed(42)
    np.random.seed(23)


class TestDecomposeHardsigmoid:
    @pytest.mark.parametrize("inplace", [False, True], ids=["Default", "Inplace"])
    @pytest.mark.parametrize(
        "input_shape",
        [
            (23,),
            (3, 7),
            (2, 3, 4),
            (1, 2, 3, 4),
        ],
        ids=lambda shape: f"{len(shape)}D",
    )
    def test__decomposition(self, input_shape, inplace):
        model = HardsigmoidModule(inplace=inplace)
        example_input = torch.empty(input_shape).uniform_(DATA_LOW, DATA_HIGH)

        exir_program_aten = torch.export.export(model, (example_input,)).module()

        assert graph_contains_any_of_ops(exir_program_aten.graph, HARDSIGMOID_TARGETS)
        # The input is cloned for every run, because the inplace variant modifies it.
        outputs_before = [
            o.detach().numpy() for o in exir_program_aten(example_input.clone())
        ]

        # Apply the optimization.
        NeutronAtenPassManager(neutron_target_spec, [DecomposeHardsigmoid()])(
            exir_program_aten
        )

        assert not graph_contains_any_of_ops(
            exir_program_aten.graph, HARDSIGMOID_TARGETS
        )

        # Check the decomposition: add -> hardtanh -> mul.
        nodes = list(exir_program_aten.graph.nodes)
        add_indices = [
            i for i, n in enumerate(nodes) if n.target == torch.ops.aten.add.Tensor
        ]
        assert len(add_indices) == 1
        i = add_indices[0]

        assert nodes[i].args[1] == 3.0
        assert nodes[i + 1].target == torch.ops.aten.hardtanh.default
        assert nodes[i + 1].args[1:] == (0.0, 6.0)
        assert nodes[i + 2].target == torch.ops.aten.mul.Tensor
        assert nodes[i + 2].args[1] == pytest.approx(1.0 / 6.0)

        outputs_after = [
            o.detach().numpy() for o in exir_program_aten(example_input.clone())
        ]

        # Make sure the model still produces the same output.
        assert len(outputs_before) == len(outputs_after)
        for j in range(len(outputs_before)):
            assert np.allclose(outputs_before[j], outputs_after[j], atol=1e-6)

    @pytest.mark.parametrize("inplace", [False, True], ids=["Default", "Inplace"])
    @pytest.mark.parametrize(
        "input_shape",
        [
            (23,),
            (3, 7),
            (2, 3, 4),
            (1, 2, 3, 4),
        ],
        ids=lambda shape: f"{len(shape)}D",
    )
    def test__full_pipeline(self, mocker, request, input_shape, inplace):
        model = HardsigmoidModule(inplace=inplace)

        graph_verifier = DetailedGraphVerifier(
            mocker,
            expected_delegated_ops={AddTensor: 1, HardTanh: 1, MulTensor: 1},
            expected_non_delegated_ops={},
        )
        dataset_creator = RandomDatasetCreator(low=DATA_LOW, high=DATA_HIGH)

        # Quantize the dataset and allow a single bit error.
        comparator = AllCloseOutputComparator(atol=1)

        lower_run_compare(
            model,
            input_shape,
            graph_verifier,
            request,
            dataset_creator,
            comparator,
            remove_quant_io_ops=True,
        )
