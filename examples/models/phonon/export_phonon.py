# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

_MESSAGE = (
    "export_phonon has been retired. Use export_audio instead.\n"
    "python -m executorch.extension.audio.export --model gradium/phonon-31m-en "
    "--backend xnnpack --out-dir phonon_exports\n"
    "See extension/audio/export/README.md for CLI options and the Python API."
)

if __name__ == "__main__":
    raise SystemExit(_MESSAGE)

raise ImportError(_MESSAGE)
