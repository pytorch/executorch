# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Expose quantizer APIs and load optional quantized kernels.

Import the public quantizer classes and configuration helpers for Arm backends.
Attempt to load portable and quantized libraries; fall back to a log message if
unavailable.

"""

import logging

from .quantization_config import QuantizationConfig  # noqa  # usort: skip
from .arm_quantizer import (  # noqa
    EthosUQuantizer,
    get_symmetric_a16w8_quantization_config,
    get_symmetric_quantization_config,
    get_uint8_io_quantization_config,
    get_vgf_snorm_quantization_config,
    TOSAQuantizer,
    VgfQuantizer,
)

# Used in tests
from .arm_quantizer_utils import is_annotated  # noqa

logger = logging.getLogger(__name__)

# Export registration must not depend on the optional host runtime.
try:
    import executorch.kernels.quantized  # noqa
except Exception:
    logger.warning(
        "Failed to load quantized_aot_lib. To run quantized kernels AOT, either build "
        "Executorch with pybindings, or load your own custom built op library using torch.ops.load_library."
    )

try:
    import executorch.extension.pybindings.portable_lib  # noqa: F401
except Exception:
    logger.warning("Failed to load optional portable_lib host runtime.")
