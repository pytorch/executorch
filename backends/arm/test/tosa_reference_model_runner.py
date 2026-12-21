# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Execute the reference-model bindings without importing PyTorch."""

import sys
from pathlib import Path

import numpy as np
from tosa_tools import tosa_reference_model as reference_model


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    with np.load(directory / "inputs.npz", allow_pickle=False) as arrays:
        inputs = [arrays[name] for name in arrays.files]
    outputs, status = reference_model.run(
        (directory / "graph.tosa").read_bytes(),
        inputs,
        verbosity=sys.argv[2],
        debug_mode=sys.argv[3] or None,
        initialize_variable_tensor_from_numpy=sys.argv[4] == "1",
        is_unbuffered=True,
    )
    if status != reference_model.GraphStatus.TOSA_VALID:
        raise RuntimeError(f"Non-valid TOSA given to reference model: {status}")
    np.savez(directory / "outputs.npz", *outputs)
