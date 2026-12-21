# Copyright 2024-2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import math

# noinspection PyUnusedImports
import pytest
import torch
from _pytest.mark import ParameterSet

from executorch.backends.nxp.backend.neutron_operator_support import (
    is_tensor_invariant_permutation,
)
from executorch.backends.nxp.backend.neutron_target_spec import NeutronTargetSpec
from executorch.backends.nxp.backend.ops_aliases import (
    ExecutorchDelegateCall,
    GetItem,
    MaxPool2DWithIndices,
    PermuteCopy,
)

from executorch.backends.nxp.tests.executorch_pipeline import to_quantized_edge_program
from executorch.backends.nxp.tests.executors import graph_contains_any_of_ops
from executorch.backends.nxp.tests.graph_verifier import DetailedGraphVerifier
from executorch.backends.nxp.tests.nsys_testing import lower_run_compare

from executorch.backends.nxp.tests.target_selection import DEFAULT_NEUTRON_TARGET
from executorch.backends.nxp.tests.use_qat import *  # noqa F403


class PermuteModule(torch.nn.Module):
    def __init__(self, perm: tuple[int, ...]):
        super().__init__()
        self.perm = perm

    def forward(self, x):
        return torch.permute(x, self.perm)


class MaxPoolPermuteModule(torch.nn.Module):
    def __init__(self, perm: tuple[int, ...]):
        super().__init__()
        self.perm = perm
        self.max_pool2d = torch.nn.MaxPool2d(
            kernel_size=1
        )  # No-op, but it enforces the channels first format.

    def forward(self, x):
        x = self.max_pool2d(x)
        return torch.permute(x, self.perm)


class PermuteMaxPoolModule(torch.nn.Module):
    def __init__(self, perm: tuple[int, ...]):
        super().__init__()
        self.perm = perm
        self.max_pool2d = torch.nn.MaxPool2d(
            kernel_size=1
        )  # No-op, but it enforces the channels first format.

    def forward(self, x):
        x = torch.permute(x, self.perm)
        return self.max_pool2d(x)


class PermuteMaxPoolPermuteModule(torch.nn.Module):
    def __init__(self, perm1: tuple[int, ...], perm2: tuple[int, ...]):
        super().__init__()
        self.perm1 = perm1
        self.perm2 = perm2
        self.max_pool2d = torch.nn.MaxPool2d(
            kernel_size=1
        )  # No-op, but it enforces the channels first format.

    def forward(self, x):
        x = torch.permute(x, self.perm1)
        x = self.max_pool2d(x)
        x = torch.permute(x, self.perm2)
        return x


class TestPermuteCopy:
    # noinspection PyMethodMayBeStatic
    def assert_delegated(
        self,
        model,
        input_shape,
        mocker,
        request,
        expected_delegated_ops=None,
        use_qat=False,
        target=DEFAULT_NEUTRON_TARGET,
    ):
        graph_verifier = DetailedGraphVerifier(
            mocker,
            expected_delegated_ops=expected_delegated_ops or {PermuteCopy: 1},
            expected_non_delegated_ops={},
        )

        lower_run_compare(
            model, input_shape, graph_verifier, request, use_qat=use_qat, target=target
        )

    # noinspection PyMethodMayBeStatic
    def assert_not_delegated(self, model, input_shape, target=DEFAULT_NEUTRON_TARGET):
        delegated_ep = to_quantized_edge_program(
            model, input_shape, target=target
        ).exported_program()

        assert not graph_contains_any_of_ops(
            delegated_ep.graph, [ExecutorchDelegateCall]
        )
        assert graph_contains_any_of_ops(delegated_ep.graph, [PermuteCopy])

    @staticmethod
    def _all_permutations_for_rank(rank: int) -> list[tuple[int, ...]]:
        return [tuple(perm) for perm in itertools.permutations(range(rank))]

    @staticmethod
    def _special_4d_permutations() -> list[ParameterSet]:
        # noinspection PyTypeChecker
        return [
            pytest.param((0, 1, 2, 3), id="identity"),
            pytest.param((0, 2, 3, 1), id="to channels last"),
            pytest.param((0, 3, 1, 2), id="to channels first"),
            pytest.param((3, 2, 1, 0), id="reverse"),
        ]

    @pytest.mark.neutron_c
    @pytest.mark.neutron_s_single(xfail="AIR-15690")
    @pytest.mark.neutron_s_multi(xfail="AIR-15690")
    def test__qat(self, mocker, request, use_qat, target):
        input_shape = (1, 3, 5, 7)
        permutation = (0, 2, 3, 1)  # NCHW -> NHWC
        model = PermuteModule(permutation)

        self.assert_delegated(
            model, input_shape, mocker, request, use_qat=use_qat, target=target
        )

    @pytest.mark.neutron_c
    @pytest.mark.parametrize(
        "permutation",
        _all_permutations_for_rank(3),
        ids=lambda perm: f"permutation = {perm}",
    )
    def test__all_permutations__3d(
        self, mocker, request, permutation: tuple[int], target
    ):
        # Avoid dimensions of size 1 and multiples of `num_macs` for a thorough test.
        input_shape = (2, 3, 5)
        model = PermuteModule(permutation)
        if permutation == (0, 1, 2):
            # Identity permutation is a no-op on Neutron. As it's the only node in the testing model, it's delegation
            #  would result in an empty graph, which is not allowed. Therefore, it's not delegated.
            self.assert_not_delegated(model, input_shape, target)
        else:
            self.assert_delegated(model, input_shape, mocker, request, target=target)

    @pytest.mark.neutron_s_single
    @pytest.mark.neutron_s_multi
    @pytest.mark.parametrize(
        "input_shape, permutation",
        [
            pytest.param((1, 16, 16), (0, 2, 1), id="3D"),
            pytest.param((1, 16, 16, 16, 16), (0, 4, 1, 2, 3), id="5D"),
        ],
    )
    def test__non_4d__neutron_s_unsupported(
        self, input_shape: tuple[int], permutation: tuple[int], target
    ):
        model = PermuteModule(permutation)
        self.assert_not_delegated(model, input_shape, target)

    @pytest.mark.neutron_c
    @pytest.mark.parametrize(
        "permutation",
        _all_permutations_for_rank(4),
        ids=lambda perm: f"permutation = {perm}",
    )
    def test__all_permutations__4d__multiple_batches(
        self, mocker, request, permutation: tuple[int], target
    ):
        # Avoid dimensions of size 1 and multiples of `num_macs` for a thorough test.
        input_shape = (2, 3, 5, 7)
        model = PermuteModule(permutation)
        if permutation == (0, 1, 2, 3):
            # Identity permutation is a no-op on Neutron. As it's the only node in the testing model, it's delegation
            #  would result in an empty graph, which is not allowed. Therefore, it's not delegated.
            self.assert_not_delegated(model, input_shape, target)
        else:
            self.assert_delegated(model, input_shape, mocker, request, target=target)

    @pytest.mark.neutron_s_single
    @pytest.mark.neutron_s_multi
    @pytest.mark.parametrize(
        "permutation",
        _all_permutations_for_rank(4),
        ids=lambda perm: f"permutation = {perm}",
    )
    def test__all_permutations__4d__single_batch(
        self, mocker, request, permutation: tuple[int], target
    ):
        # The input and output batch must be `1`. Prepare the shape so this requirement will be satisfied.
        input_shape = [1, 2, 3, 4]
        input_shape[permutation[0]] = 1
        input_shape = tuple(input_shape)

        model = PermuteModule(permutation)
        if is_tensor_invariant_permutation(list(input_shape), list(permutation)):
            # Invariant permutation is a no-op on Neutron. As it's the only node in the testing model, it's delegation
            #  would result in an empty graph, which is not allowed. Therefore, it's not delegated.
            self.assert_not_delegated(model, input_shape, target)
        else:
            # Currently there is a bug in the NeutronCompiler (AIR-15690) which causes this case to fail.
            with pytest.raises(
                RuntimeError,
                match="Model converted with neutron-converter has `[5689]` operators instead of `1`",
            ):
                self.assert_delegated(
                    model, input_shape, mocker, request, target=target
                )

    @pytest.mark.neutron_s_single
    @pytest.mark.neutron_s_multi
    @pytest.mark.parametrize(
        "input_shape, permutation",
        [
            pytest.param(
                (1, 8, 8, 16), (1, 0, 2, 3), id="Input batch=1, output batch=8"
            ),
            pytest.param(
                (8, 1, 8, 16), (1, 0, 2, 3), id="Input batch=8, output batch=1"
            ),
            pytest.param((2, 8, 8, 16), (0, 2, 3, 1), id="Input & output batch=2"),
        ],
    )
    def test__multiple_batches__neutron_s_unsupported(
        self, input_shape: tuple[int], permutation: tuple[int], target
    ):
        model = PermuteModule(permutation)
        self.assert_not_delegated(model, input_shape, target)

    @pytest.mark.neutron_s_single
    @pytest.mark.neutron_s_multi
    @pytest.mark.parametrize(
        "permutation, make_input_shape",
        [
            # The input shape is `(1, inpH, inpW, inpC)`.
            pytest.param(
                (0, 2, 1, 3),
                lambda _: (1, 4096 + 1, 2, 2),
                id="ABC -> BAC, inpH = 4096 + 1",
            ),
            pytest.param(
                (0, 2, 1, 3),
                lambda _: (1, 2, 4096 + 1, 2),
                id="ABC -> BAC, inpW = 4096 + 1",
            ),
            pytest.param(
                (0, 1, 3, 2),
                lambda _: (1, 2, 4096 + 1, 2),
                id="ABC -> ACB, inpW = 4096 + 1",
            ),
            pytest.param(
                (0, 3, 2, 1),
                lambda _: (1, 65536 + 1, 2, 2),
                id="ABC -> CBA, inpH = 65536 + 1",
            ),
            pytest.param(
                (0, 3, 2, 1),
                lambda _: (1, 2, 4096 + 1, 2),
                id="ABC -> CBA, inpW = 4096 + 1",
            ),
            pytest.param(
                (0, 3, 2, 1),
                lambda spec: (1, 65535 + 1, spec.get_word_size(), 2),
                id="ABC -> CBA, inpH * inpW = (65535 + 1) * WORD",
            ),
            pytest.param(
                (0, 3, 1, 2),
                lambda _: (1, 2, 65536 + 1, 2),
                id="ABC -> CAB, inpW = 65536 + 1",
            ),
            pytest.param(
                (0, 3, 1, 2),
                lambda _: (1, 4096 + 1, 2, 2),
                id="ABC -> CAB, inpH = 4096 + 1",
            ),
            pytest.param(
                (0, 3, 1, 2),
                lambda spec: (1, spec.get_word_size(), 65535 + 1, 2),
                id="ABC -> CAB, inpH * inpW = WORD * (65535 + 1)",
            ),
        ],
    )
    def test__permutation_limits_exceeded__neutron_s_unsupported(
        self, permutation: tuple[int], make_input_shape, target
    ):
        input_shape = make_input_shape(NeutronTargetSpec(target))
        model = PermuteModule(permutation)
        self.assert_not_delegated(model, input_shape, target)

    @pytest.mark.neutron_s_single
    @pytest.mark.neutron_s_multi
    def test__tiling_limit_exceeded__neutron_s_unsupported(self, target):
        # `ABC -> BCA` has no extra limits, so only `2 * inpC * inpW * inpH < 0.7 * TCM_SIZE` applies.
        permutation = (0, 2, 3, 1)
        tcm_size = NeutronTargetSpec(target).get_tcm_size()

        # The largest `inpC` which still satisfies the limit, with `inpH = inpW = 2`.
        max_channels = math.ceil(0.7 * tcm_size / (2 * 2 * 2)) - 1
        input_shape = (1, 2, 2, max_channels + 1)

        model = PermuteModule(permutation)
        self.assert_not_delegated(model, input_shape, target)

    # The `inpH <= 65536`, `inpW <= 65536` and `inpH * inpW <= 65535 * WORD` limits are not tested here. A shape
    #  exactly at any of them exceeds the tiling limit `2 * inpC * inpW * inpH < 0.7 * TCM_SIZE` (on every target
    #  for the `inpH * inpW` limit, and on imx943 for the `65536` limits), so it is never delegated.
    @pytest.mark.xfail(strict=True, raises=RuntimeError, reason="AIR-15690")
    @pytest.mark.neutron_s_single
    @pytest.mark.neutron_s_multi
    @pytest.mark.parametrize(
        "permutation, input_shape",
        [
            # The input shape is `(1, inpH, inpW, inpC)`.
            pytest.param((0, 2, 1, 3), (1, 4096, 2, 2), id="ABC -> BAC, inpH = 4096"),
            pytest.param((0, 2, 1, 3), (1, 2, 4096, 2), id="ABC -> BAC, inpW = 4096"),
            pytest.param((0, 1, 3, 2), (1, 2, 4096, 2), id="ABC -> ACB, inpW = 4096"),
            pytest.param((0, 3, 2, 1), (1, 2, 4096, 2), id="ABC -> CBA, inpW = 4096"),
            pytest.param((0, 3, 1, 2), (1, 4096, 2, 2), id="ABC -> CAB, inpH = 4096"),
        ],
    )
    def test__permutation_limits_satisfied__neutron_s(
        self, mocker, request, permutation: tuple[int], input_shape: tuple[int], target
    ):
        model = PermuteModule(permutation)
        self.assert_delegated(model, input_shape, mocker, request, target=target)

    @pytest.mark.xfail(strict=True, raises=RuntimeError, reason="AIR-15698")
    @pytest.mark.neutron_s_single
    @pytest.mark.neutron_s_multi
    def test__tiling_limit_satisfied__neutron_s(self, mocker, request, target):
        # `ABC -> BCA` has no extra limits, so only `2 * inpC * inpW * inpH < 0.7 * TCM_SIZE` applies.
        permutation = (0, 2, 3, 1)
        tcm_size = NeutronTargetSpec(target).get_tcm_size()

        # The largest `inpC` which still satisfies the limit, with `inpH = inpW = 2`.
        max_channels = math.ceil(0.7 * tcm_size / (2 * 2 * 2)) - 1
        input_shape = (1, 2, 2, max_channels)

        model = PermuteModule(permutation)
        self.assert_delegated(model, input_shape, mocker, request, target=target)

    @pytest.mark.neutron_c
    @pytest.mark.parametrize("permutation", _special_4d_permutations())
    def test__special_permutations__4d__channels_first_input__multiple_batches(
        self, mocker, request, permutation: tuple[int], target
    ):
        # Avoid dimensions of size 1 and multiples of `num_macs` for a thorough test.
        input_shape = (2, 3, 5, 7)
        model = MaxPoolPermuteModule(permutation)
        expected_delegated_ops = {MaxPool2DWithIndices: 1, GetItem: 1, PermuteCopy: 1}
        self.assert_delegated(
            model,
            input_shape,
            mocker,
            request,
            expected_delegated_ops=expected_delegated_ops,
            target=target,
        )

    @pytest.mark.neutron_c
    @pytest.mark.parametrize("permutation", _special_4d_permutations())
    def test__special_permutations__4d__channels_first_output__multiple_batches(
        self, mocker, request, permutation: tuple[int], target
    ):
        # Avoid dimensions of size 1 and multiples of `num_macs` for a thorough test.
        input_shape = (2, 3, 5, 7)
        model = PermuteMaxPoolModule(permutation)
        expected_delegated_ops = {MaxPool2DWithIndices: 1, GetItem: 1, PermuteCopy: 1}
        self.assert_delegated(
            model,
            input_shape,
            mocker,
            request,
            expected_delegated_ops=expected_delegated_ops,
            target=target,
        )

    @pytest.mark.neutron_c
    @pytest.mark.parametrize("perm1", _special_4d_permutations())
    @pytest.mark.parametrize("perm2", _special_4d_permutations())
    def test__special_permutations__4d__channels_first_io__multiple_batches(
        self, mocker, request, perm1: tuple[int], perm2: tuple[int], target
    ):
        # Avoid dimensions of size 1 and multiples of `num_macs` for a thorough test.
        input_shape = (2, 3, 5, 7)
        model = PermuteMaxPoolPermuteModule(perm1, perm2)
        expected_delegated_ops = {MaxPool2DWithIndices: 1, GetItem: 1, PermuteCopy: 2}
        self.assert_delegated(
            model,
            input_shape,
            mocker,
            request,
            expected_delegated_ops=expected_delegated_ops,
            target=target,
        )

    @pytest.mark.neutron_c
    @pytest.mark.parametrize(
        "permutation",
        [
            pytest.param((0, 1, 2, 3, 4), id="identity"),
            pytest.param((0, 2, 3, 4, 1), id="to channels last"),
            pytest.param((0, 4, 1, 2, 3), id="to channels first"),
            pytest.param((4, 3, 2, 1, 0), id="reverse"),
            pytest.param((4, 2, 3, 0, 1), id="perm = (4, 2, 3, 0, 1)"),
        ],
    )
    def test__5d(self, mocker, request, permutation: tuple[int], target):
        # Avoid dimensions of size 1 and multiples of `num_macs` for a thorough test.
        input_shape = (2, 3, 5, 3, 5)
        model = PermuteModule(permutation)
        if permutation == (0, 1, 2, 3, 4):
            # Identity permutation is a no-op on Neutron. As it's the only node in the testing model, it's delegation
            #  would result in an empty graph, which is not allowed. Therefore, it's not delegated.
            self.assert_not_delegated(model, input_shape, target)
        else:
            self.assert_delegated(model, input_shape, mocker, request, target=target)

    @pytest.mark.xfail(
        strict=True, reason="MaxPool is not yet supported for Neutron-S."
    )
    @pytest.mark.neutron_s_single
    @pytest.mark.neutron_s_multi
    @pytest.mark.parametrize("permutation", _special_4d_permutations())
    def test__special_permutations__4d__channels_first_input__single_batch(
        self, mocker, request, permutation: tuple[int], target
    ):
        input_shape = [1, 16, 16, 16]
        model = MaxPoolPermuteModule(permutation)
        expected_delegated_ops = {MaxPool2DWithIndices: 1, GetItem: 1, PermuteCopy: 1}
        self.assert_delegated(
            model,
            input_shape,
            mocker,
            request,
            expected_delegated_ops=expected_delegated_ops,
            target=target,
        )

    @pytest.mark.xfail(
        strict=True, reason="MaxPool is not yet supported for Neutron-S."
    )
    @pytest.mark.neutron_s_single
    @pytest.mark.neutron_s_multi
    @pytest.mark.parametrize("permutation", _special_4d_permutations())
    def test__special_permutations__4d__channels_first_output__single_batch(
        self, mocker, request, permutation: tuple[int], target
    ):
        input_shape = [1, 16, 16, 16]
        model = PermuteMaxPoolModule(permutation)
        expected_delegated_ops = {MaxPool2DWithIndices: 1, GetItem: 1, PermuteCopy: 1}
        self.assert_delegated(
            model,
            input_shape,
            mocker,
            request,
            expected_delegated_ops=expected_delegated_ops,
            target=target,
        )

    @pytest.mark.xfail(
        strict=True, reason="MaxPool is not yet supported for Neutron-S."
    )
    @pytest.mark.neutron_s_single
    @pytest.mark.neutron_s_multi
    @pytest.mark.parametrize("perm1", _special_4d_permutations())
    @pytest.mark.parametrize("perm2", _special_4d_permutations())
    def test__special_permutations__4d__channels_first_io__single_batch(
        self, mocker, request, perm1: tuple[int], perm2: tuple[int], target
    ):
        input_shape = [1, 16, 16, 16]
        model = PermuteMaxPoolPermuteModule(perm1, perm2)
        expected_delegated_ops = {MaxPool2DWithIndices: 1, GetItem: 1, PermuteCopy: 2}
        self.assert_delegated(
            model,
            input_shape,
            mocker,
            request,
            expected_delegated_ops=expected_delegated_ops,
            target=target,
        )
