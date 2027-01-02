# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace
from unittest.mock import ANY, Mock

import pytest
from executorch.backends.test import zephyr_bundleio as bundleio


@pytest.mark.parametrize(
    "target,use_bundleio",
    [("cortex-m55", True), ("cortex-m55", False), ("cortex-m7", False)],
)
def test_serialize_preserves_default_dispatch(
    tmp_path, monkeypatch, target, use_bundleio
):
    from executorch.backends.arm.test.tester import serialize
    from executorch.backends.cortex_m.target_config import CortexMTargetConfig
    from executorch.backends.cortex_m.test.tester import CortexMSerialize

    program = SimpleNamespace(buffer=b"pte")
    runner = Mock()
    runner.session.profile = {"targets": {"cortex-m55": {}}}
    monkeypatch.setattr(bundleio, "runner", runner if use_bundleio else None)

    elf_path = tmp_path / "runner.elf"
    elf_path.touch()
    get_elf_path = Mock(return_value=str(elf_path))
    run_fvp = Mock()
    monkeypatch.setattr(serialize, "get_elf_path", get_elf_path)
    monkeypatch.setattr(serialize, "run_target", run_fvp)

    stage = CortexMSerialize(CortexMTargetConfig.from_target_string(target))
    stage.run(program)
    result = stage.run_artifact(())

    if use_bundleio:
        runner.run.assert_called_once_with(program, [], target, 120)
        get_elf_path.assert_not_called()
        run_fvp.assert_not_called()
        assert result is runner.run.return_value
    else:
        get_elf_path.assert_called_once_with(
            "corstone-300", False, build_dir_suffix=f"_{target}"
        )
        run_fvp.assert_called_once_with(
            program, [], ANY, "corstone-300", str(elf_path), 120
        )
        runner.run.assert_not_called()
        assert result is run_fvp.return_value
