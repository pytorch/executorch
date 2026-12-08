# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any

from executorch.exir.native import NativeProgramManager, to_native
from torch.export import ExportedProgram


def audio_package(
    programs: dict[str, ExportedProgram],
    *,
    model: str,
    sample_rate: int,
    format_version: int,
    **metadata: Any,
) -> NativeProgramManager:
    """Lower all methods with the metadata required by a Native audio model directory."""
    return to_native(
        programs,
        metadata={
            "model": model,
            "sample_rate": sample_rate,
            "format_version": format_version,
            **metadata,
        },
    )
