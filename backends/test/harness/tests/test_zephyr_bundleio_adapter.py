# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from executorch.backends.test import zephyr_bundleio as bundleio

pytest_plugins = ["pytester"]


ROOT = Path(__file__).resolve().parents[4]


pytestmark = pytest.mark.skipif(
    not (ROOT / "src/executorch").is_dir(),
    reason="Requires an ExecuTorch source checkout",
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int8, torch.bfloat16])
def test_output_dimension_order(tmp_path, dtype):
    from executorch.exir.tensor import scalar_type_enum

    expected = torch.arange(24).reshape(2, 3, 4).to(dtype)
    physical = expected.permute(2, 0, 1).contiguous()
    (tmp_path / "output-0.bin").write_bytes(
        physical.view(torch.uint8).numpy().tobytes()
    )
    descriptors = [
        {
            "scalar_type": scalar_type_enum(dtype),
            "shape": [2, 3, 4],
            "dim_order": [2, 0, 1],
            "nbytes": physical.nbytes,
        }
    ]
    torch.testing.assert_close(
        bundleio.read_outputs(descriptors, tmp_path)[0], expected
    )


@pytest.mark.parametrize("shape", [[], [0, 2]])
def test_scalar_and_empty_outputs(tmp_path, shape):
    expected = torch.ones(shape)
    (tmp_path / "output-0.bin").write_bytes(expected.numpy().tobytes())
    descriptors = [
        {
            "scalar_type": 6,
            "shape": shape,
            "dim_order": list(range(len(shape))),
            "nbytes": expected.nbytes,
        }
    ]
    torch.testing.assert_close(
        bundleio.read_outputs(descriptors, tmp_path)[0], expected
    )


def test_bundle_real_inputs(tmp_path):
    from executorch.devtools.bundled_program.serialize import (
        deserialize_from_flatbuffer_to_bundled_program,
    )
    from executorch.exir import to_edge

    class Model(torch.nn.Module):
        def forward(self, x):
            return x + x

    inputs = (torch.tensor([2.0, 7.0]),)
    program = to_edge(torch.export.export(Model(), inputs)).to_executorch()

    def capture(bundle, target, output, **kwargs):
        assert target == "example-target"
        assert kwargs == {"verify": False, "timeout": 12}
        bpte = deserialize_from_flatbuffer_to_bundled_program(Path(bundle).read_bytes())
        case = bpte.method_test_suites[0].test_cases[0]
        assert bytes(case.inputs[0].val.data) == inputs[0].numpy().tobytes()
        assert not case.expected_outputs
        output.mkdir()
        (output / "output-0.bin").write_bytes((inputs[0] * 2).numpy().tobytes())
        return {
            "success": True,
            "outputs": [
                {"scalar_type": 6, "shape": [2], "dim_order": [0], "nbytes": 8}
            ],
        }

    session = SimpleNamespace(prepare=lambda target: None, run=capture)
    runner = bundleio.Runner(session, tmp_path / "results")
    outputs = runner.run(program, inputs, "example-target", 12)
    torch.testing.assert_close(outputs[0], inputs[0] * 2)
    assert len(list((tmp_path / "results").glob("*/program.bpte"))) == 1


@pytest.mark.parametrize("target", ["ethos-u85-256", "ethos-u55-256", "cortex-m7"])
def test_unsupported_target_skips_before_setup(monkeypatch, tmp_path, target):
    session = Mock(board="example", profile={"targets": {"ethos-u55-128": {}}})
    monkeypatch.setattr(bundleio, "runner", bundleio.Runner(session, tmp_path))
    with pytest.raises(
        pytest.skip.Exception, match=f"example does not support {target}"
    ):
        bundleio.runner_for(target)
    session.prepare.assert_not_called()


@pytest.mark.parametrize("workers", [2, "auto"])
def test_reject_parallel_access(monkeypatch, workers):
    monkeypatch.setattr(bundleio, "runner", None)
    options = {"zephyr_bundleio": "example", "numprocesses": workers}
    config = SimpleNamespace(
        getoption=lambda name, default=None: options.get(name, default)
    )
    with pytest.raises(pytest.UsageError, match="-n 0"):
        bundleio.pytest_configure(config)


def test_selection_does_not_prepare_firmware(pytester):
    pytester.makeini(f'[pytest]\npythonpath = "{(ROOT / "src").as_posix()}"\n')
    pytester.makeconftest(
        'pytest_plugins = ["executorch.backends.test.zephyr_bundleio"]'
    )
    pytester.makepyfile(
        """
        from executorch.backends.test import zephyr_bundleio

        def test_selected():
            runner = zephyr_bundleio.runner
            assert runner is not None
            assert not runner.session.prepared
        """
    )
    pytester.runpytest_subprocess(
        "--zephyr-bundleio=mps4/corstone320/fvp", "-q"
    ).assert_outcomes(passed=1)


def test_preparation_does_not_consume_test_timeout(monkeypatch, tmp_path):
    now = 12
    monkeypatch.setattr(bundleio, "time", SimpleNamespace(monotonic=lambda: now))
    hook = Mock()
    item = SimpleNamespace(config=SimpleNamespace(hook=hook))
    settings = namedtuple("Settings", ["timeout"])(5)
    runner = bundleio.Runner(None, tmp_path, timer=(item, settings, 15))

    with runner.setup_time():
        hook.pytest_timeout_cancel_timer.assert_called_once_with(item=item)
        hook.pytest_timeout_set_timer.assert_not_called()
        now = 99

    hook.pytest_timeout_set_timer.assert_called_once_with(
        item=item, settings=settings._replace(timeout=3)
    )


def test_default_collection_with_nested_conftest(pytester):
    pytester.makeini(f'[pytest]\npythonpath = "{(ROOT / "src").as_posix()}"\n')
    nested = pytester.path / "outer" / "nested"
    nested.mkdir(parents=True)
    (nested / "conftest.py").write_text(
        "def pytest_addoption(parser, pluginmanager):\n"
        '    pluginmanager.import_plugin("executorch.backends.test.zephyr_bundleio")\n'
    )
    (nested / "test_example.py").write_text("def test_example():\n    pass\n")
    pytester.runpytest_subprocess("outer", "-q").assert_outcomes(passed=1)


@pytest.mark.parametrize("board_target", [None, "ethos-u55", "unsupported"])
def test_flow_selection_respects_bundleio_board(monkeypatch, board_target):
    from executorch.backends.test.suite import conftest as suite

    flows = {
        name: SimpleNamespace(name=name, backend=name, zephyr_target=target)
        for name, target in (("cpu", None), ("u55", "ethos-u55"), ("u85", "ethos-u85"))
    }
    monkeypatch.setattr(suite, "all_flows", lambda: flows)
    config = SimpleNamespace(addinivalue_line=lambda *args: None)
    session = SimpleNamespace(
        board="example",
        default_target=lambda target: target if target == board_target else None,
    )
    monkeypatch.setattr(
        bundleio, "runner", SimpleNamespace(session=session) if board_target else None
    )

    if board_target == "unsupported":
        with pytest.raises(pytest.UsageError, match="No test flow supports Zephyr"):
            suite.pytest_configure(config)
    else:
        suite.pytest_configure(config)
        assert list(config._test_flows) == (["u55"] if board_target else list(flows))
