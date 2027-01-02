# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess  # nosec B404
import sys
import textwrap
from pathlib import Path

import pytest


# Run the subprocess from a source checkout with ExecuTorch installed.
pytestmark = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[4] / "src/executorch").is_dir(),
    reason="Requires an ExecuTorch source checkout",
)


def test_quantized_export_without_portable_runtime():
    # A subprocess keeps operator registrations from other tests out of this check.
    script = textwrap.dedent(
        """
        import sys

        import torch

        sys.modules["executorch.extension.pybindings.portable_lib"] = None

        import executorch.backends.arm.quantizer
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
    # Ignore PYTHONPATH so the checkout cannot shadow the installed package.
    result = subprocess.run(  # nosec B603 - Fixed interpreter and test script.
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
