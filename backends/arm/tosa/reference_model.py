# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess  # nosec B404 - bundled worker
import sys
import tempfile
from importlib import resources
from pathlib import Path

import numpy as np


def run_tosa_reference_model(
    graph: bytes,
    inputs_np: list[np.ndarray],
    *,
    verbosity: str,
    debug_mode: str | None = None,
    initialize_variable_tensor_from_numpy: bool = False,
) -> list[np.ndarray]:
    """Run a serialized graph, isolating the reference model when requested."""
    if os.environ.get("EXECUTORCH_TOSA_REF_MODEL_SUBPROCESS") == "1":
        # Keep the reference model's OpenMP runtime separate from PyTorch's.
        worker = resources.files("executorch.backends.arm.test").joinpath(
            "tosa_reference_model_runner.py"
        )
        with tempfile.TemporaryDirectory() as directory, resources.as_file(
            worker
        ) as script:
            path = Path(directory)
            (path / "graph.tosa").write_bytes(graph)
            np.savez(path / "inputs.npz", *inputs_np)
            subprocess.run(  # nosec B603 - bundled worker
                [
                    sys.executable,
                    str(script),
                    directory,
                    verbosity,
                    debug_mode or "",
                    str(int(initialize_variable_tensor_from_numpy)),
                ],
                check=True,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            )
            with np.load(path / "outputs.npz", allow_pickle=False) as outputs:
                outputs_np = [outputs[name] for name in outputs.files]
    else:
        from tosa_tools import tosa_reference_model as reference_model

        outputs_np, status = reference_model.run(
            graph,
            inputs_np,
            verbosity=verbosity,
            debug_mode=debug_mode,
            initialize_variable_tensor_from_numpy=initialize_variable_tensor_from_numpy,
            is_unbuffered=True,
        )
        if status != reference_model.GraphStatus.TOSA_VALID:
            raise RuntimeError(f"Non-valid TOSA given to reference model: {status}")

    return outputs_np
