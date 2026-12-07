#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/utils.sh"
CMAKE_ARGS="${CMAKE_ARGS:-} -DEXECUTORCH_BUILD_ESP_NN_PYBINDS=ON" \
    install_executorch "$@"
