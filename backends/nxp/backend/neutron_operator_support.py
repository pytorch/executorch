# Copyright 2025-2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
from executorch.backends.nxp.backend.neutron_target_spec import NeutronTargetSpec
from torch.fx import Node


def is_tensor_invariant_permutation(
    input_shape: list[int], permutation: list[int]
) -> bool:
    def input_dim_is_not_one(index):
        return input_shape[index] != 1

    new_permutation = list(filter(input_dim_is_not_one, permutation))

    return new_permutation == sorted(new_permutation)


def transposition_is_supported_on_neutron(
    input_shape: list[int],
    permutation: list[int],
    neutron_target_spec: NeutronTargetSpec,
) -> bool:
    """This function determines if the current NeutronSoftware properly supports a `Transpose` operator with given
     `input_shape` and `permutation`.

    :param input_shape: The shape of the main input tensor of the `Transpose` operator.
    :param permutation: The permutation the `Transpose` operator is computing.
    :param neutron_target_spec: Object for querying the target platform to retrieve its properties.
    """
    if neutron_target_spec.is_subsystem():
        # The Neutron documentation doesn't specify the supported rank, but the restrictions later on use C, H and W,
        #  which implies a 4D requirement. Experiments with show that the NeutronCompiler can handle some 3D
        #  transpositions as well, but the Neutron team recommends to stick to 4D only for now.
        if not (len(permutation) == len(input_shape) == 4):
            return False

        # Tiling is not supported at the moment so input and output size together must not exceed 70% of TCM size.
        if 2.0 * math.prod(input_shape[1:]) >= 0.7 * neutron_target_spec.get_tcm_size():
            return False

        # Some permutations have extra restrictions:
        _, h, w, c = input_shape
        match permutation:
            # ABC -> BAC: inpH <= 4096 and inpW <= 4096
            case [0, 2, 1, 3]:
                if not (h <= 4096 and w <= 4096):
                    return False
            # ABC -> ACB: inpW <= 4096
            case [0, 1, 3, 2]:
                if not (w <= 4096):
                    return False
            # ABC -> CBA: inpH <= 65536 and inpW <= 4096 and inpH * inpW <= 65535 * WORD
            case [0, 3, 2, 1]:
                if not (
                    h <= 65536
                    and w <= 4096
                    and h * w <= 65535 * neutron_target_spec.get_word_size()
                ):
                    return False
            # ABC -> CAB: inpW <= 65536 and inpH <= 4096 and inpH * inpW <= 65535 * WORD
            case [0, 3, 1, 2]:
                if not (
                    w <= 65536
                    and h <= 4096
                    and h * w <= 65535 * neutron_target_spec.get_word_size()
                ):
                    return False

        return True

    else:
        # Neutron C currently supports all transpositions.
        return True


def activation_supported_on_target(
    node: Node,
) -> bool:
    """This function determines if the current NeutronSoftware properly supports an activation operator represented by the given node.

    :param node: The node representing the activation operator.
    """
    # Prevent circular import
    from executorch.backends.nxp.backend.ir.converter.node_converter import (
        NodeConverter,
    )

    return NodeConverter.uses_quantization_type_for_io(
        node,
        supported_types=[torch.int8, torch.uint8],
        input_indices=[0],
        output_indices=[0],
    )
