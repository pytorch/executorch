# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Backward-compatible shim for ``executorch.extension.audio.frontend.whisper_log_mel``."""

import sys
import warnings

from executorch.extension.audio.frontend.whisper_log_mel import (  # noqa: F401
    _export_processor_model as _export_processor_model,
    export_processor as export_processor,
    main as main,
    WhisperAudioProcessor as WhisperAudioProcessor,
)

__all__ = [
    "WhisperAudioProcessor",
    "export_processor",
    "main",
]

_DEPRECATION_NOTICE = (
    "executorch.extension.audio.mel_spectrogram is deprecated and will be "
    "removed in a future release; use "
    "executorch.extension.audio.frontend.whisper_log_mel instead."
)

if __name__ == "__main__":
    sys.stderr.write(f"DeprecationWarning: {_DEPRECATION_NOTICE}\n")
    main()
else:
    warnings.warn(_DEPRECATION_NOTICE, DeprecationWarning, stacklevel=2)
