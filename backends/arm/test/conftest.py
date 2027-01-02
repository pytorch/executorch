# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Pytest hooks and fixtures for the Arm test suite."""

from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import pytest

logger: logging.Logger = logging.getLogger(__name__)
_expected_xfail_nodeids: set[str] = set()


# ==== Pytest hooks ====


def pytest_configure(config):
    pytest._test_options = {}  # type: ignore[attr-defined]

    if getattr(config.option, "llama_inputs", False) and config.option.llama_inputs:
        pytest._test_options["llama_inputs"] = config.option.llama_inputs  # type: ignore[attr-defined]
    if getattr(config.option, "dump_artifacts", False) and config.option.dump_artifacts:
        pytest._test_options["dump_artifacts"] = config.option.dump_artifacts  # type: ignore[attr-defined]

    logging.basicConfig(stream=sys.stdout)
    seed, seed_label = _setup_random_seed()
    config._test_seed = seed
    config._test_seed_label = seed_label

    if os.environ.get("TEST_RUNTIME_IS_NOT_OSS", "0") != "1":
        # This imports/uses torch early, which doesn't work in some Buck2 test environments.
        # Since this only makes randomness deterministic (reducing flakiness), it's mainly meant for
        # local/OSS project test runs.
        _set_random_seed(seed)


def pytest_report_header(config):
    return config._test_seed_label


def pytest_runtest_logreport(report) -> None:
    if report.when in ("setup", "call"):
        wasxfail = getattr(report, "wasxfail", "")
        if (
            report.outcome == "skipped"
            and wasxfail
            and not wasxfail.startswith("[NOTRUN]")
        ):
            _expected_xfail_nodeids.add(report.nodeid)
        return

    if report.when != "teardown" or report.nodeid not in _expected_xfail_nodeids:
        return

    _expected_xfail_nodeids.remove(report.nodeid)
    if report.outcome != "passed":
        return

    dump_artifacts = getattr(pytest, "_test_options", {}).get("dump_artifacts")
    if not dump_artifacts:
        return

    test_name = report.nodeid.rsplit("::", 1)[-1].replace(",", "_").replace(" ", "")
    artifact_dir = Path(dump_artifacts) / test_name
    if artifact_dir.is_dir():
        (artifact_dir / "_xfailed_test").touch()


def _mark_rife_vgf_xfails_for_model_converter_below_minimum_version(
    items, reason: str
) -> None:
    for item in items:
        nodeid = item.nodeid.lower()
        if "test_rife.py" not in nodeid or "vgf_quant" not in nodeid:
            continue
        item.add_marker(pytest.mark.xfail(reason=reason, strict=False))


def _has_rife_vgf_quant_tests(items) -> bool:
    return any(
        "test_rife.py" in item.nodeid.lower() and "vgf_quant" in item.nodeid.lower()
        for item in items
    )


def _remove_unused_fvp_marks(items):
    from executorch.backends.test import zephyr_bundleio

    runner = zephyr_bundleio.runner
    if runner is None:
        return
    from executorch.backends.arm.test import common

    markers = [
        mark.mark
        for family, mark in (
            ("ethos-u55", common.XfailIfNoCorstone300),
            ("ethos-u85", common.XfailIfNoCorstone320),
        )
        if runner.session.default_target(family) is not None
    ]
    # These marks may be created before pytest_configure selects the board.
    for item in items:
        for node in item.listchain():
            node.own_markers[:] = [
                mark for mark in node.own_markers if mark not in markers
            ]


def pytest_collection_modifyitems(config, items):
    _remove_unused_fvp_marks(items)
    if not _has_rife_vgf_quant_tests(items):
        return

    try:
        from executorch.backends.arm.vgf.model_converter import (
            get_model_converter_minimum_version_failure_reason,
            get_model_converter_version_text,
            MIN_MODEL_CONVERTER_VERSION_FOR_VGF_TESTS,
        )
    except Exception:
        logger.warning(
            "Could not import the model-converter version helpers; leaving the "
            "RIFE VGF quant tests unmarked.",
            exc_info=True,
        )
        return

    version_text = get_model_converter_version_text()
    if version_text is None:
        return

    reason = get_model_converter_minimum_version_failure_reason(
        version_text,
        MIN_MODEL_CONVERTER_VERSION_FOR_VGF_TESTS,
        requirement_name="the copied RIFE VGF quant tests",
    )
    if reason is None:
        return
    _mark_rife_vgf_xfails_for_model_converter_below_minimum_version(items, reason)


def pytest_addoption(parser, pluginmanager):
    pluginmanager.import_plugin("executorch.backends.test.zephyr_bundleio")

    def try_addoption(*args, **kwargs):
        try:
            parser.addoption(*args, **kwargs)
        except Exception:  # nosec B110 - pytest redefines options, safe to ignore
            pass

    try_addoption(
        "--llama_inputs",
        nargs="+",
        help="List of two files. Firstly .pt file. Secondly .json",
    )
    try_addoption(
        "--dump_artifacts",
        dest="dump_artifacts",
        metavar="DIR",
        help="Dump Arm test artifacts into DIR/<test-name>.",
    )


def pytest_sessionstart(session):
    pass


def pytest_sessionfinish(session, exitstatus):
    pass


# ==== End of Pytest hooks =====


# ==== Pytest fixtures =====


@pytest.fixture(autouse=True)
def enable_vulkan_validation_for_vgf_tests(request, monkeypatch) -> None:
    """Configure Vulkan validation for VGF tests only when explicitly requested.

    Dedicated VGF/VKML test entry points set EXECUTORCH_VGF_VULKAN_VALIDATION
    when validation is required. Generic pytest/Buck runs leave it unset, so
    validation-specific integration tests can skip cleanly on hosts without the
    Vulkan SDK or Khronos validation layer.

    """
    if "vgf" not in request.node.nodeid.lower():
        return

    from executorch.backends.arm.test import runner_utils

    if not runner_utils._vulkan_validation_requested():
        return

    configured_env = runner_utils._enable_vulkan_validation(dict(os.environ))
    for variable in (
        "VK_LAYER_PATH",
        "VK_ADD_LAYER_PATH",
        "VK_INSTANCE_LAYERS",
        "VK_KHRONOS_VALIDATION_REPORT_FLAGS",
        "VK_KHRONOS_VALIDATION_LOG_FILENAME",
        "VK_KHRONOS_VALIDATION_DEBUG_ACTION",
        runner_utils.VULKAN_VALIDATION_MESSAGE_FILTER_ENV,
        runner_utils.VULKAN_VALIDATION_OBJECT_LIFETIME_ENV,
        runner_utils.VULKAN_VALIDATION_CORE_ENV,
    ):
        value = configured_env.get(variable)
        if value is not None:
            monkeypatch.setenv(variable, value)


@pytest.fixture(autouse=True)
def set_random_seed(request):
    """Control random numbers in Arm test suite. Default behavior is to use a
    fixed seed (0), which ensures reproducible tests. Use the env variable
    TEST_SEED to set a custom session seed, or set it to RANDOM to choose a
    random session seed.

    Examples:
    As default use fixed seed (0) for reproducible tests
        pytest --config-file=/dev/null --verbose -s --color=yes  backends/arm/test/ops/test_avg_pool.py -k <TESTCASE>
    Use a random seed for the test session
        TEST_SEED=RANDOM pytest --config-file=/dev/null --verbose -s --color=yes  backends/arm/test/ops/test_avg_pool.py -k <TESTCASE>
    Rerun with a specific seed
        TEST_SEED=3478246 pytest --config-file=/dev/null --verbose -s --color=yes  backends/arm/test/ops/test_avg_pool.py -k <TESTCASE>

    """
    _set_random_seed(request.config._test_seed)


def _setup_random_seed():
    seed_env = os.environ.get("TEST_SEED", "0")
    if seed_env == "RANDOM":
        random.seed()  # reset seed, in case any other test has fiddled with it
        seed = random.randint(0, 2**32 - 1)  # nosec B311 - non-crypto seed for tests
        seed_label = f"TEST_SEED=RANDOM using:{seed}"
    elif str.isdigit(seed_env):
        seed = int(seed_env)
        seed_label = f"TEST_SEED={seed}"
    else:
        raise TypeError("TEST_SEED env variable must be integers or the string RANDOM")

    return seed, seed_label


def _set_random_seed(seed):
    import torch

    random.seed(seed)
    torch.manual_seed(seed)


# ==== End of Pytest fixtures =====


def is_option_enabled(option: str, fail_if_not_enabled: bool = False) -> bool:
    """Returns whether an option is successfully enabled, i.e. if the flag was
    given to pytest and the necessary requirements are available.

    The optional parameter 'fail_if_not_enabled' makes the function raise a
    RuntimeError instead of returning False.

    """
    if hasattr(pytest, "_test_options") and option in pytest._test_options and pytest._test_options[option]:  # type: ignore[attr-defined]
        return True
    else:
        if fail_if_not_enabled:
            raise RuntimeError(f"Required option '{option}' for test is not enabled")
        else:
            return False


def get_option(option: str) -> Any | None:
    """Returns the value of an pytest option if it is set, otherwise None.

    Args:
        option (str): The option to check for.

    """
    if option in pytest._test_options:  # type: ignore[attr-defined]
        return pytest._test_options[option]  # type: ignore[attr-defined]
    return None
