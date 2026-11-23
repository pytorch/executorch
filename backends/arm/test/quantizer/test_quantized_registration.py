# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess  # nosec B404
import sys
import textwrap
from pathlib import Path

import pytest


# These checks exercise the source checkout, which is absent from Buck packages.
pytestmark = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[4] / "src/executorch").is_dir(),
    reason="Requires an ExecuTorch source checkout",
)


def test_quantized_export_without_portable_runtime(tmp_path):
    # A subprocess keeps operator registrations from other tests out of this check.
    script = textwrap.dedent(
        """
        import inspect
        import sys
        from pathlib import Path

        import torch

        sys.modules["executorch.extension.pybindings.portable_lib"] = None

        from executorch.backends.arm.quantizer import EthosUQuantizer

        assert Path(inspect.getfile(EthosUQuantizer)).resolve().is_relative_to(
            Path(sys.argv[1])
        )
        from executorch.exir import to_edge

        class Quantize(torch.nn.Module):
            def forward(self, x):
                q = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    x, 0.25, 0, -128, 127, torch.int8
                )
                return torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    q, 0.25, 0, -128, 127, torch.int8
                )

        program = torch.export.export(Quantize(), (torch.ones(4),))
        to_edge(program).to_executorch()

        from executorch.backends.test.suite.flows.arm import ARM_ETHOS_U55_FLOW
        assert ARM_ETHOS_U55_FLOW.name == "arm_ethos_u55"
        """
    )
    root = Path(__file__).resolve().parents[4]
    checkout = tmp_path / "review-checkout"
    checkout.mkdir()
    (checkout / "src").symlink_to(root / "src", target_is_directory=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(checkout / "src")
    result = subprocess.run(  # nosec B603 - Fixed interpreter and test script.
        [sys.executable, "-c", script, str(root)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
