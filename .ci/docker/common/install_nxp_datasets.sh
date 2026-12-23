#!/bin/bash
# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Cache the datasets the NXP jobs load through torchvision in NXP_DATASET_CACHE,
# so CI jobs link them into ./data instead of downloading them each run. Jobs
# fall back to torchvision's download if the cache is missing.

set -exu

CIFAR10_URL="https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_MD5="c58f30108f718f92721af3b95e74349a"

cifar10_dir="${NXP_DATASET_CACHE}/cifar10"
archive="$(mktemp)"

curl -fSL --retry 5 --retry-all-errors --connect-timeout 30 --no-progress-meter \
    -o "${archive}" "${CIFAR10_URL}"
echo "${CIFAR10_MD5}  ${archive}" | md5sum -c -

mkdir -p "${cifar10_dir}"
tar -xzf "${archive}" -C "${cifar10_dir}"
rm -f "${archive}"

chmod -R a+rX "${NXP_DATASET_CACHE}"
