# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The lerobot[libero] packages the SmolVLA scripts need. lerobot is not an ExecuTorch
dependency, and lerobot[libero] pins the transformers and LIBERO versions below, which a
plain lerobot install leaves out, so a script checks all of them before anything imports
lerobot. This module imports none of them."""

from importlib.metadata import PackageNotFoundError, version

from packaging.specifiers import SpecifierSet

LEROBOT_INSTALL = 'pip install "lerobot[libero]>=0.7.0,<0.8"'
REQUIREMENTS = {
    "lerobot": ">=0.7.0,<0.8",
    "transformers": ">=5.22,<5.23",
    "hf-libero": ">=0.1.4,<0.2",
}


def check_requirements() -> None:
    """Raise unless every package of REQUIREMENTS is installed at its version."""
    for package, requirement in REQUIREMENTS.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = None
        if installed is None or installed not in SpecifierSet(requirement):
            raise ImportError(
                f"{package}{requirement} is required, got {installed or 'none'}; "
                f"please install it with: {LEROBOT_INSTALL}"
            )
