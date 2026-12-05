# Helion kernels in the MLX backend

[Helion](https://github.com/pytorch/helion) compiles kernels written in a
PyTorch-like DSL to Metal. This directory holds the Helion kernels the MLX
backend can run in place of its own ops, picked per call from a **target**
pinned offline for one chip.

## Pieces

| File | What it holds |
|---|---|
| `registry.py` | The target model: `HelionTarget(name, chip, ops)`, each `HelionOp(op, variants)`; a `Variant` pins the call it serves (`call`: exact tensor shapes, an int argument possibly an `IntRange`), its `PinnedLaunch`es (kernel, config, exact arguments, and input wiring: `Arg`, `View`, `Positions`, `Output`), and its `results`. Registration checks every variant's wiring, that its tensor sizes are exact, and that no two variants of an op can serve the same call. |
| `codegen/` | The capture of a pinned launch (`capture.py`: `helion.runtime.capture_metal_launches`, `MetalLaunch.to_mlx`). |

## Tests

`test/test_helion.py` covers the registry with stub kernels.
