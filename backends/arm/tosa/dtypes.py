# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Logical TOSA types and graph metadata, independent of the wire format."""

from enum import Enum

TOSA_CONTROL_FLOW_REGION_NAME_META = "tosa_control_flow_region_name"
TOSA_CONTROL_FLOW_SOURCE_NODE_META = "tosa_control_flow_source_node"
TOSA_TENSOR_NAME_META = "tosa_tensor_name"
TOSA_OUTPUT_DTYPES_META = "tosa_output_dtypes"


class TosaSpecialDtype(Enum):
    """Special TOSA dtypes not natively expressed in PyTorch."""

    FP4E2M1 = "FP4E2M1"
    FP6E2M3 = "FP6E2M3"
    FP6E3M2 = "FP6E3M2"
    INT48 = "INT48"
    INT4 = "INT4"
    SHAPE = "SHAPE"

    @staticmethod
    def meta_key() -> str:
        """Return the FX ``meta`` key that stores special dtypes.

        Returns:
            str: Metadata key used to encode :class:`TosaSpecialDtype`.

        """
        return "tosa_special_dtype"

    def max(self):
        match self:
            case self.INT4:
                return 7
            case self.INT48:
                return 2**47 - 1
            case _:
                raise ValueError(f"Unrecognized TosaSpecialDtype {self}.")

    def min(self):
        match self:
            case self.INT4:
                return -7
            case self.INT48:
                return -(2**47)
            case _:
                raise ValueError(f"Unrecognized TosaSpecialDtype {self}.")
