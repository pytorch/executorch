# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compatibility imports for partitioner factories in extension.export_util."""

from executorch.extension.export_util.partitioner import (
    get_coreml_partitioner,
    get_ethosu_partitioner,
    get_openvino_partitioner,
    get_qnn_partitioner,
    get_samsung_partitioner,
    get_tosa_partitioner,
    get_vgf_partitioner,
    get_vulkan_partitioner,
    get_xnnpack_partitioner,
)

__all__ = [
    "get_coreml_partitioner",
    "get_ethosu_partitioner",
    "get_openvino_partitioner",
    "get_qnn_partitioner",
    "get_samsung_partitioner",
    "get_tosa_partitioner",
    "get_vgf_partitioner",
    "get_vulkan_partitioner",
    "get_xnnpack_partitioner",
]
