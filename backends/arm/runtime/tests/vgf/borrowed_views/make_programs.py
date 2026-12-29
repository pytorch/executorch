# Copyright 2026 Arm Limited and/or its affiliates.
# SPDX-License-Identifier: BSD-3-Clause
"""Generate packed ReLU graphs and valid or deliberately incompatible PTEs."""

import argparse
import json
import shutil
import subprocess  # nosec B404
from pathlib import Path


def _run_tool(tool: str, *args: str) -> None:
    """Run a trusted host tool selected by CMake or the local developer."""
    executable = shutil.which(tool)
    if executable is None:
        raise FileNotFoundError(f"Cannot find executable: {tool}")
    subprocess.run(  # nosec B603
        [str(Path(executable).absolute()), *args], check=True, shell=False
    )


def graph(directory: Path, shape: list[int], converter: str) -> bytes:
    """Compile a static FP32 ReLU in the supplied physical dimension order."""
    tensor = "tensor<" + "x".join(map(str, shape)) + "xf32>"
    source = directory / "relu.mlir"
    output = directory / "relu.vgf"
    source.write_text(
        f"""module {{
  func.func @main(%input: {tensor}) -> {tensor} {{
    %0 = tosa.clamp %input {{min_val = 0.0 : f32, max_val = 3.40282347E+38 : f32}} : ({tensor}) -> {tensor}
    return %0 : {tensor}
  }}
}}
""",
        encoding="utf-8",
    )
    _run_tool(
        converter,
        "-i",
        str(source),
        "-o",
        str(output),
        "--disable-replicated-composites",
    )
    data = output.read_bytes()
    if not data:
        raise ValueError("Empty ReLU graph")
    return data


def generate(
    directory: Path, height: int, width: int, args: argparse.Namespace
) -> None:
    """Wrap one VGF payload in five execution plans with identical byte
    counts.
    """
    directory.mkdir(parents=True, exist_ok=True)
    shape = [1, 4, height, width]
    payload = graph(directory, shape, args.converter)
    paths = []
    for name in ("direct", "mixed", "swapped", "alias", "layout"):
        sizes = [1, 4, height // 2, width * 2] if name == "layout" else shape
        tensor = {
            "val_type": "Tensor",
            "val": {"scalar_type": "FLOAT", "sizes": sizes, "dim_order": [0, 1, 2, 3]},
        }
        result = 0 if name == "alias" else 1
        slots = [1, 0] if name == "swapped" else [0, result]
        call = {"instr_args_type": "DelegateCall", "instr_args": {"args": slots}}
        instructions = [call]
        if name == "mixed":
            instructions.append(
                {
                    "instr_args_type": "MoveCall",
                    "instr_args": {"move_from": 1, "move_to": 2},
                }
            )
            result = 2
        plan = {
            "name": "forward",
            "values": [tensor, tensor, tensor],
            "inputs": [0],
            "outputs": [result],
            "delegates": [
                {"id": "VgfBackend", "processed": {"location": "INLINE", "index": 0}}
            ],
            "operators": [],
            "non_const_buffer_sizes": [0],
            "chains": [
                {"inputs": [0], "outputs": [result], "instructions": instructions}
            ],
        }
        program = {
            "execution_plan": [plan],
            "constant_buffer": [],
            "constant_segment": {"segment_index": 0, "offsets": [0]},
            "backend_delegate_data": [{"data": list(payload)}],
        }
        path = directory / f"{name}.json"
        path.write_text(json.dumps(program), encoding="utf-8")
        paths.append(str(path))
    _run_tool(args.flatc, "-b", "-o", str(directory), args.schema, *paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--converter", default="model-converter")
    parser.add_argument("--flatc", default="flatc")
    parser.add_argument("--schema", required=True)
    options = parser.parse_args()
    for h, w in ((64, 64), (720, 1280)):
        generate(options.out / f"{h}x{w}", h, w, options)
