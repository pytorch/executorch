# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe
"""TOSA configuration of the shared permute/view propagation passes."""

from collections.abc import Sequence
from typing import Any

import torch
from executorch.backends.arm._passes.tosa_lowering_utils import rescale_parameters
from executorch.backends.arm.tosa.mapping import TosaSpecialDtype
from executorch.backends.transforms.canonicalize_view_copy_permute_pass import (
    CanonicalizeViewCopyPermutePass,
)
from executorch.backends.transforms.fuse_duplicate_users_pass import (
    build_node_signature,
    DO_NOT_FUSE_DUPLICATE_META_KEY,
)
from executorch.backends.transforms.propagate_view_copy_permute_pass import (
    PropagateViewCopyPermuteDownPass as _DownPass,
    PropagateViewCopyPermutePass as _BasePass,
    PropagateViewCopyPermuteUpPass as _UpPass,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass

from .arm_pass import ArmPass
from .fuse_duplicate_users_pass import TOSA_EXCLUDED_TARGETS
from .remove_permutes_around_elementwise_tosa_ops import (
    RemovePermutesAroundElementwiseTosaOps,
)


class TosaPropagationOverrides(_BasePass):
    """TOSA-specific answers to the propagation pass's extension points.

    Kept apart from the pass itself so the algorithm can be shared with backends
    that have no TOSA dialect.

    """

    def duplicate_user_fusion_exclusions(self) -> frozenset:
        return TOSA_EXCLUDED_TARGETS

    _REDUCTION_TARGETS = {
        exir_ops.edge.aten.mean.dim,
    }
    _ARG_UPDATE_TARGETS = {
        *_REDUCTION_TARGETS,
        exir_ops.edge.aten.slice_copy.Tensor,
    }

    def blocks_moving(
        self,
        moving_node: torch.fx.Node,
        frontier: torch.fx.Node,
        next_nodes: Sequence[torch.fx.Node],
    ) -> bool:
        # INT48 storage is not laid out like the int32 fake tensor used for
        # metadata, so permuting it would address the packed data incorrectly.
        return moving_node.target in self._permute_targets and any(
            self._node_or_inputs_are_int48(candidate)
            for candidate in (frontier, *next_nodes)
        )

    def tolerates_shape_after_move(self, next_node: torch.fx.Node, shape: Any) -> bool:
        # Moving a view across a TABLE changes the shape the lookup table
        # operates on. Ethos-U85 miscompiles a TABLE fed by a MAC op when that
        # operand is [N, 1, 1, C] with N > 1 (MLBEDSW-11805), so keep the view
        # on the other side of the table in that case.
        if next_node.target != exir_ops.backend.tosa.TABLE.default:
            return True
        return not self._is_unsafe_table_operand_shape(shape)

    @staticmethod
    def _is_unsafe_table_operand_shape(shape: Any) -> bool:
        """Whether a TABLE reading ``shape`` is miscompiled on Ethos-U85."""
        return (
            shape is not None
            and len(shape) == 4
            and all(isinstance(dim, int) for dim in shape)
            and shape[0] > 1
            and shape[1] == 1
            and shape[2] == 1
        )

    @staticmethod
    def _node_or_inputs_are_int48(node: torch.fx.Node) -> bool:
        special_dtype_key = TosaSpecialDtype.meta_key()
        return node.meta.get(special_dtype_key) == TosaSpecialDtype.INT48 or any(
            input_node.meta.get(special_dtype_key) == TosaSpecialDtype.INT48
            for input_node in node.all_input_nodes
        )

    def make_fusion_pass(self) -> ExportPass | None:
        if self.exported_program is None:
            return None
        return RemovePermutesAroundElementwiseTosaOps(self.exported_program)

    def is_transparent(self, node: torch.fx.Node) -> bool:
        return (
            super().is_transparent(node)
            or node.target == exir_ops.backend.tosa.RESCALE.default
        )

    def is_swappable(self, next_node: torch.fx.Node) -> bool:
        # Arm normalizes reductions to keepdim=True before this pass runs, so a
        # non-keepdim reduction here means the pipeline is misordered. The
        # shared pass merely declines; Arm wants to hear about it.
        if next_node.target in self._REDUCTION_TARGETS:
            keep_dim = (
                next_node.args[2]
                if len(next_node.args) > 2
                else next_node.kwargs.get("keepdim")
            )
            if keep_dim is not True:
                raise RuntimeError(
                    f"{self.__class__.__name__} expects keep_dim=True for "
                    f"reduction ops to simplify propagation logic, got "
                    f"{keep_dim} for node {next_node.name}."
                )
        return super().is_swappable(next_node)

    def is_backend_elementwise(self, node: torch.fx.Node) -> bool:
        return node.target == exir_ops.backend.tosa.TABLE.default or (
            node.target == exir_ops.backend.tosa.RESCALE.default
            and self._is_per_tensor_rescale(node)
        )

    def _layout_dependent_inputs(
        self, node: torch.fx.Node, rank: int
    ) -> list[torch.fx.Node]:
        if node.target == exir_ops.backend.tosa.TABLE.default:
            return list(node.all_input_nodes[:1])
        return super()._layout_dependent_inputs(node, rank)

    def blocks_crossing(self, node: torch.fx.Node) -> bool:
        return node.target == exir_ops.backend.tosa.SCATTER.default

    def is_elementwise(self, node: torch.fx.Node) -> bool:
        if node.target == exir_ops.backend.tosa.RESCALE.default:
            return self._is_per_tensor_rescale(node)
        return super().is_elementwise(node)

    def _is_per_tensor_rescale(self, node: torch.fx.Node) -> bool:
        if len(node.args) < 3:
            return False
        input_nodes = node.all_input_nodes
        if len(input_nodes) != 1:
            return False
        special_dtype_key = TosaSpecialDtype.meta_key()
        if input_nodes[0].meta.get(special_dtype_key) != node.meta.get(
            special_dtype_key
        ):
            return False
        scales = rescale_parameters(node)[0]
        return not isinstance(scales, Sequence) or len(scales) == 1


class PropagateViewCopyPermuteUpPass(TosaPropagationOverrides, _UpPass, ArmPass):
    def blocks_moving(
        self,
        moving_node: torch.fx.Node,
        frontier: torch.fx.Node,
        next_nodes: Sequence[torch.fx.Node],
    ) -> bool:
        if super().blocks_moving(moving_node, frontier, next_nodes):
            return True
        if moving_node.target not in self._permute_targets:
            return False

        for node in next_nodes:
            if node.target != exir_ops.edge.aten.slice_copy.Tensor:
                continue
            source = node.args[0]
            if not isinstance(source, torch.fx.Node) or len(source.users) < 2:
                continue
            if self._keep_permute_local(source, node, moving_node):
                return True
        return False

    @staticmethod
    def _static_numel(node: torch.fx.Node) -> int | None:
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor) or not all(
            isinstance(d, int) for d in value.shape
        ):
            return None
        return value.numel()

    def _keep_permute_local(
        self, source: torch.fx.Node, part: torch.fx.Node, permute: torch.fx.Node
    ) -> bool:
        full = self._static_numel(source)
        local = self._static_numel(part)
        if full is None or local is None:
            return False

        # Match the same operator, dimensions and kwargs as duplicate-user
        # fusion, ignoring the slice that supplies the input.
        signature = build_node_signature(permute, positional_arg_start=1)
        if signature is None or permute.meta.get(DO_NOT_FUSE_DUPLICATE_META_KEY):
            return 2 * local <= full

        # A permutation that only moves singleton axes is a reshape. Let
        # the shared pass decide when to merge these across an output cat.
        dims = self._dim_arg(permute.args[1])
        is_reshape = CanonicalizeViewCopyPermutePass._is_singleton_permutation
        if isinstance(dims, Sequence) and is_reshape(part.meta["val"].shape, dims):
            return False

        total = local
        matched = False
        shared_branches = int(len(permute.users) > 1)
        for user in source.users:
            if user is part:
                continue
            candidate = user
            if user.target == exir_ops.edge.aten.slice_copy.Tensor:
                if len(user.users) != 1:
                    continue
                candidate = next(iter(user.users))
            if (
                candidate.target != permute.target
                or candidate.meta.get(DO_NOT_FUSE_DUPLICATE_META_KEY)
                or build_node_signature(candidate, positional_arg_start=1) != signature
            ):
                continue
            if candidate is user:
                # Reusing an existing full transpose adds no transpose volume.
                return False

            size = self._static_numel(user)
            if (
                size is None
                or len(user.all_input_nodes) != 1
                or any(isinstance(arg, torch.SymInt) for arg in user.args[2:])
                or not self._can_cross_next_nodes(candidate, [user])
                or super().blocks_moving(candidate, candidate, [user])
                or self._maybe_swap_permute_args(candidate, user) is None
            ):
                continue
            matched = True
            total += size
            shared_branches += int(len(candidate.users) > 1)

        if matched and shared_branches != len(source.users):
            # On a tie, hoist to remove duplicate operators at no extra volume.
            return total < full
        # Apply the 50% threshold to a single permutation, or to the group
        # when every slice feeds multiple consumers in the same layout.
        return 2 * total <= full


class PropagateViewCopyPermuteDownPass(TosaPropagationOverrides, _DownPass, ArmPass):
    pass
