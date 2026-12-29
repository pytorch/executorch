#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

git submodule sync --recursive
for attempt in 1 2 3; do
  if git submodule update --init --recursive; then
    exit 0
  else
    submodule_status=$?
  fi
  if [ "${attempt}" -eq 3 ]; then
    exit "${submodule_status}"
  fi
  echo "Submodule update failed (attempt ${attempt}/3); retrying..." >&2
  sleep "$((attempt * 5))"
done
