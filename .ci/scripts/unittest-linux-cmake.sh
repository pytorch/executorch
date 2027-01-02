#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
set -eux

# Cap pytest-xdist's `auto` workers to the container's CPU quota.
source .ci/scripts/pytest-parallelism.sh

python -m pip install -r backends/arm/requirements-arm-tosa.txt

bash .ci/scripts/tests/vulkan/test_vulkan_cmake_package.sh

source .ci/scripts/setup-hf-cache.sh

# Run pytest with coverage
pytest -n auto --cov=./ --cov-report=xml
# Run gtest
LLVM_PROFDATA=llvm-profdata-12 LLVM_COV=llvm-cov-12 \
test/run_oss_cpp_tests.sh

cmake -S . -B cmake-out \
  -DEXECUTORCH_BUILD_TESTS=ON \
  -DEXECUTORCH_BUILD_XNNPACK=ON \
  -DEXECUTORCH_BUILD_DEVTOOLS=ON \
  -DEXECUTORCH_ENABLE_EVENT_TRACER=ON
cmake --build cmake-out --target xnnpack_operator_metadata_test \
  --parallel "$(nproc)"
ctest --test-dir cmake-out -R '^xnnpack_operator_metadata_test$' \
  --output-on-failure --no-tests=error --verbose
