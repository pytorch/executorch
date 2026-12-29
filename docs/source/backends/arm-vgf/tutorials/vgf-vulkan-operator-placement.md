# Choose and verify operator placement with VGF and Vulkan

Export the same four operations twice. First let VGF claim the regions it
supports, then place sigmoid on Vulkan. You will inspect the delegate calls
in each program and run the mixed program twice with different device settings.

Use the ExecuTorch checkout and Arm&reg; environment from
{doc}`vgf-getting-started`. Run the commands from the repository root.
For native execution you need a VGF-capable driver or the Graph and Tensor
emulation layers. The example README has the full prerequisites and the
native and Android build commands. [Shared example README](https://github.com/pytorch/executorch/blob/main/examples/arm/vgf_vulkan_shared/README.md)

## Export with ordinary VGF-first placement

The example applies `avg_pool2d` to an FP32 tensor of shape `[1, 3, 8, 8]`,
applies sigmoid, then returns `x * x + 0.25`. It uses the VGF FP profile
(`TOSA-1.0+FP`) and passes `VgfPartitioner` before `VulkanPartitioner`
to `to_edge_transform_and_lower`. Vulkan can claim regions left by VGF.

```bash
source examples/arm/arm-scratch/setup_path.sh
python -m examples.arm.vgf_vulkan_shared.export \
    --default-placement --output-dir out/placement/default
```

## Reserve sigmoid for Vulkan

Run the exporter again with its original mixed-placement behavior. Use a
second directory to keep both sets of artifacts.

```bash
python -m examples.arm.vgf_vulkan_shared.export \
    --output-dir out/placement/split
```

The model, inputs, and partitioner order are identical. The second export
adds the existing `KeepSigmoidForVulkan` check to the VGF partitioner.

```python
partitioner = [
    VgfPartitioner(spec, additional_checks=[KeepSigmoidForVulkan()]),
    VulkanPartitioner(),
]
```

The check declines sigmoid for VGF, which lets Vulkan claim it. The first
export passes an empty list of additional checks. You can inspect both
paths in the [exporter](https://github.com/pytorch/executorch/blob/main/examples/arm/vgf_vulkan_shared/export.py).

## Read the graph and verify the execution plan

```bash
python - <<'PY'
import json
from pathlib import Path

for name in ("default", "split"):
    folder = Path("out/placement") / name
    manifest = json.loads((folder / "manifest.json").read_text())
    print(name, "->".join(manifest["delegate_call_order"]))
    print("CPU KernelCall instructions:", manifest["cpu_kernel_calls"])
    print((folder / "edge_graph.txt").read_text())
PY
```

In each graph, find `backend_id` under each `lowered_module`. Read the
`call_function` targets in that subgraph to locate the operations, then find
the enclosing `executorch_call_delegate` that uses the module. Compare the
result with `delegate_call_order` in the manifest.

| Export | Expected placement for this model | CPU kernel calls |
| --- | --- | --- |
| Ordinary VGF-first | With all four operations claimed by VGF, one `VgfBackend` call contains pooling, sigmoid, multiply, and add. | `[]` |
| Sigmoid reserved for Vulkan | `VgfBackend` (pooling) → `VulkanBackend` (sigmoid) → `VgfBackend` (multiply and add). | `[]` |

The exporter reads the serialized `forward` plan from the bytes it writes
to the PTE. It resolves each `DelegateCall` to its backend ID and each
`KernelCall` to its operator name. Both exports require full delegation.
The split export also requires the exact three-call sequence. The ordinary
export reports the placement produced by your checkout, so its graph is the
place to look if backend coverage changes.

## Run the same mixed PTE with and without device sharing

Follow the [native build instructions](https://github.com/pytorch/executorch/blob/main/examples/arm/vgf_vulkan_shared/README.md#build)
to build the runner. From the repository root, run the following commands
in a shell with the Arm environment configured. If you used a different
native build directory, adjust `BUILD` below.

Both processes load `out/placement/split/vgf_vulkan_vgf.pte` and use the
same input and PyTorch reference output. The legacy run starts only if
the shared run succeeds.

```bash
(
    BUILD=cmake-out/vgf-vulkan-shared
    RUNNER="$(find "$BUILD" -type f -name vgf_vulkan_shared_runner -print -quit)" || exit 1
    if [ ! -x "$RUNNER" ]; then
        echo "Build vgf_vulkan_shared_runner in $BUILD first." >&2
        exit 1
    fi

    "$RUNNER" out/placement/split &&
        "$RUNNER" out/placement/split --legacy
)
```

| Check | What to look for |
| --- | --- |
| Shared device identity | On the first run, `Shared VkDevice verified` prints matching VGF and Vulkan device handles. The runner pre-registers a VGF-capable device and gives both delegates the same name, group, and `lookup_only` mode. |
| Numerical parity | On **both** runs, `PASS iteration=... max_abs_error=...` means the output passed an element-wise comparison with PyTorch (`atol=1e-5`, `rtol=1e-4`). Each load/run/destroy cycle ends with `PASS teardown cycle=...`. |

In shared mode, the runner verifies that the Vulkan adapter uses the
VGF-created device before loading the model. The legacy run skips this
check and loads the model without sharing options. In both modes, the PTE
determines the delegate order and the runner checks numerical parity
after each execution.
