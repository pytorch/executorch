#!/usr/bin/env python
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
from pathlib import Path

import test_base
import test_clean_install
import test_cpp_sdk
import test_shared_libraries
from examples.models import Backend, Model

if __name__ == "__main__":
    # Before anything else, because this is the check that fails the way a user
    # fails: with only the dependencies the wheel declares.
    with tempfile.TemporaryDirectory() as work_dir:
        test_clean_install.run_tests(Path(work_dir))

    # coremltools does not support linux aarch64 yet and install from the source fails on runtime
    # https://github.com/apple/coremltools/issues/1254
    # https://github.com/apple/coremltools/issues/2195

    test_base.test_esp_nn_scratch_install()

    from executorch.extension.pybindings.portable_lib import (
        _get_registered_backend_names,
    )

    registered = _get_registered_backend_names()

    # OpenVINO backend uses dlopen (no build-time SDK dependency), so it
    # is compiled into the wheel on all Linux architectures.
    assert (
        "OpenvinoBackend" in registered
    ), f"OpenvinoBackend not found in registered backends: {registered}"
    print("✓ OpenvinoBackend is registered")

    # The wheel ships the runtime, the kernels, the delegate, the thread pool and
    # the profiler as separate shared libraries now, so check that each has
    # exactly one owner and that all of them are loadable.
    with tempfile.TemporaryDirectory() as work_dir:
        test_shared_libraries.run_tests(Path(work_dir))

    # And that a C++ application outside the wheel can actually use those
    # libraries, which nothing above covers.
    with tempfile.TemporaryDirectory() as work_dir:
        test_cpp_sdk.run_tests(Path(work_dir))

    test_base.run_tests(
        model_tests=[
            test_base.ModelTest(
                model=Model.Mv3,
                backend=Backend.XnnpackQuantizationDelegation,
            ),
        ]
    )
