# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from executorch.backends.test import zephyr_bundleio as bundleio

pytest_plugins = ["pytester"]


# These checks exercise the source checkout, which is absent from Buck packages.
pytestmark = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[4] / "src/executorch").is_dir(),
    reason="Requires an ExecuTorch source checkout",
)


@pytest.fixture
def board_runner():
    runner = Mock()
    runner.session.board = "example"
    runner.session.profile = {"targets": {"ethos-u55-128": {}, "ethos-u85-256": {}}}
    return runner


def test_strict_kernel_mode_rejects_cpu_fallback(monkeypatch, board_runner):
    from executorch.backends.arm.ethosu import EthosUCompileSpec
    from executorch.backends.arm.test.tester.serialize import Serialize
    from executorch.exir import to_edge

    class Model(torch.nn.Module):
        def forward(self, x):
            return x + x

    inputs = (torch.ones(2),)
    program = to_edge(torch.export.export(Model(), inputs)).to_executorch()
    monkeypatch.setattr(bundleio, "runner", board_runner)
    stage = Serialize(
        EthosUCompileSpec("ethos-u85-256"), None, zephyr_target="ethos-u85-256"
    )
    stage.run(program)
    with pytest.raises(ValueError, match="CPU operators"):
        stage.run_artifact(inputs)
    board_runner.run.assert_not_called()


def test_profile_macs_only_replace_defaults(tmp_path, monkeypatch):
    from executorch.backends.arm.test import common

    monkeypatch.setattr(bundleio, "runner", None)
    assert common.get_u85_compile_spec().target == "ethos-u85-128"
    monkeypatch.setattr(
        bundleio,
        "runner",
        SimpleNamespace(
            session=SimpleNamespace(default_target=lambda npu: npu + "-256")
        ),
    )
    assert common.get_u85_compile_spec().target == "ethos-u85-256"
    assert common.get_u85_compile_spec(macs=128).target == "ethos-u85-128"
    assert common.get_u55_compile_spec().target == "ethos-u55-256"


@pytest.mark.parametrize(
    "target,custom_stage",
    [
        (None, False),
        ("ethos-u55-128", False),
        ("ethos-u55-256", False),
        ("ethos-u55-128", True),
    ],
)
def test_export_shares_bundle_inputs(monkeypatch, board_runner, target, custom_stage):
    from executorch.backends.arm.ethosu import EthosUCompileSpec
    from executorch.backends.arm.test.tester.arm_tester import ArmTester, ToExecutorch

    class Model(torch.nn.Module):
        def forward(self, x):
            return x + x

    monkeypatch.setattr(bundleio, "runner", board_runner if target else None)
    inputs = (torch.ones(128),)
    stage = ToExecutorch() if custom_stage else None
    tester = ArmTester(Model(), inputs, EthosUCompileSpec(target or "ethos-u55-128"))
    tester.export().to_edge_transform_and_lower(partitioners=[]).to_executorch(stage)
    plan = tester.get_artifact().executorch_program.execution_plan[0]
    shared = target == "ethos-u55-128" and not custom_stage
    assert (plan.values[plan.inputs[0]].val.allocation_info is None) == shared
    assert plan.values[plan.outputs[0]].val.allocation_info is not None
    assert sum(plan.non_const_buffer_sizes) == inputs[0].nbytes * (1 if shared else 2)


@pytest.mark.parametrize("selected", [False, True])
def test_serialize_preserves_default_dispatch(
    tmp_path, monkeypatch, board_runner, selected
):
    from executorch.backends.arm.ethosu import EthosUCompileSpec
    from executorch.backends.arm.test.tester import serialize
    from executorch.backends.arm.test.tester.arm_tester import ArmTester
    from executorch.backends.test.harness.stages import StageType

    expected = [torch.tensor([3.0])]
    inputs = (torch.tensor([1.5]),)
    tester = ArmTester(torch.nn.Identity(), inputs, EthosUCompileSpec("ethos-u85-256"))

    def run_sample(artifact, actual_inputs, target, timeout):
        assert artifact is program
        assert actual_inputs == list(inputs)
        assert target == "ethos-u85-256"
        return expected

    def run_fvp(*args):
        assert not selected
        return expected

    elf = tmp_path / "runner.elf"
    elf.touch()
    monkeypatch.setattr(serialize, "get_elf_path", lambda *args, **kwargs: str(elf))
    monkeypatch.setattr(serialize, "run_target", run_fvp)
    board_runner.run.side_effect = run_sample
    monkeypatch.setattr(bundleio, "runner", board_runner if selected else None)
    tester.export().to_edge_transform_and_lower(partitioners=[]).to_executorch()
    program = tester.get_artifact()
    tester.serialize()
    assert tester.stages[StageType.SERIALIZE].run_artifact(inputs) == expected


def test_removes_only_supported_fvp_availability_marks(pytester):
    src = Path(__file__).resolve().parents[4] / "src"
    pytester.makeini(f"[pytest]\npythonpath = {src}\n")
    pytester.makeconftest(
        'pytest_plugins = ["executorch.backends.arm.test.conftest"]\nfrom executorch.backends.arm.test import common'
    )
    pytester.makepyfile(
        """
        import pytest
        from executorch.backends.arm.test import common

        @common.XfailIfNoCorstone320
        def test_function():
            pass

        @common.XfailIfNoCorstone320
        class TestBoard:
            def test_method(self):
                pass

        @common.XfailIfNoCorstone320()
        def test_called_decorator(request):
            assert not list(request.node.iter_markers("xfail"))

        @pytest.mark.parametrize(
            "value", [pytest.param(1, marks=common.XfailIfNoCorstone320())]
        )
        def test_parameter_mark(request, value):
            assert not list(request.node.iter_markers("xfail"))

        @pytest.mark.xfail(reason="unrelated regression", strict=True)
        def test_other():
            assert False
    """
    )
    pytester.runpytest_subprocess(
        "--zephyr-bundleio=mps4/corstone320/fvp", "-q"
    ).assert_outcomes(passed=4, xfailed=1)
