# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from executorch.backends.qualcomm._passes import (
    ConstantFolding,
    DecomposeAny,
    DecomposeCastToBool,
    DecomposeReciprocal,
    FoldQDQ,
    RecomposeHadamard,
    RemoveRedundancy,
    TagPositionalSinCos,
)
from executorch.backends.qualcomm._passes.qnn_pass_manager import QnnPassManager
from executorch.backends.qualcomm.utils.constants import QCOM_PASS_ACTIVATE_KEY


class QnnHtpPassManager(QnnPassManager):
    """
    Pass manager for the HTP backend.

    Extends QnnPassManager with HTP-specific graph transformations.
    """

    @classmethod
    def get_default_pass_activations(cls):
        # Reciprocal no longer appears at to_edge stage as it is decomposed in the export/annotation pipeline.
        # The current change is intended to proactively prepare for the upcoming deprecation of the export pipeline.
        pass_activations = super().get_default_pass_activations()
        pass_activations.extend([(DecomposeReciprocal, True)])
        pass_activations.append((DecomposeCastToBool, True))
        pass_activations.append((TagPositionalSinCos, True))
        return pass_activations

    @classmethod
    def get_passes_dependency_for_capture_program(cls):
        # Reciprocal no longer appears at to_edge stage as it is decomposed in the export/annotation pipeline.
        # The current change is intended to proactively prepare for the upcoming deprecation of the export pipeline.
        deps = super().get_passes_dependency_for_capture_program()
        deps.update({DecomposeReciprocal: [RemoveRedundancy]})
        deps.update({DecomposeCastToBool: [ConstantFolding, DecomposeAny, FoldQDQ]})
        return deps

    @classmethod
    def _move_terminal_passes_to_end(cls, passes):
        # Run it last, just before the terminal passes, so it tags the graph
        # the partitioner sees.
        passes = cls._move_to_end(passes, [TagPositionalSinCos])
        return super()._move_terminal_passes_to_end(passes)

    def _check_dep_table(self, dep_table, passes_job):
        if not any(
            self._pass_class(p) is TagPositionalSinCos
            and isinstance(entry, dict)
            and entry.get(QCOM_PASS_ACTIVATE_KEY)
            for p, entry in passes_job.items()
        ):
            return
        later = [
            getattr(that, "__name__", repr(that))
            for that, these in dep_table.items()
            if self._pass_class(that) not in self._get_terminal_passes()
            and TagPositionalSinCos in map(self._pass_class, these)
        ]
        if later:
            raise ValueError(
                f"dep_table orders {', '.join(later)} after TagPositionalSinCos, "
                "which always runs last, before the terminal passes."
            )

    @classmethod
    def get_annotation_passes(cls, convert_linear_to_conv2d: bool = False):
        passes = [DecomposeReciprocal, RecomposeHadamard]
        passes.extend(
            super().get_annotation_passes(
                convert_linear_to_conv2d=convert_linear_to_conv2d,
            )
        )
        return passes

    @classmethod
    def get_export_passes(cls):
        # DecomposeReciprocal should be placed in the export pipeline, as it depends on
        # LiftConstantScalarOperands to lift the scalar operand.
        passes = [DecomposeReciprocal]
        passes.extend(super().get_export_passes())
        return passes
