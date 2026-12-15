# Model Export

Export lowers a PyTorch model to the ExecuTorch Vulkan backend: `torch.export`,
then `to_edge_transform_and_lower` with a `VulkanPartitioner`, then
`to_executorch`. See `docs/source/backends/vulkan/vulkan-overview.md` for the
minimal Python example and `vulkan-partitioner.md` for partitioner options.

## Example models

`examples/vulkan/export.py` exports any model registered in
`examples/models/__init__.py`. Run from the repository root:

```shell
python -m examples.vulkan.export -m mv2 -o ${OUTPUT_DIR}
```

Useful flags (see `examples/vulkan/README.md`):

- `-d` — export with dynamic shapes.
- `-b` — write a bundled program (`.bpte`) with test cases for correctness
  checking (see [validation.md](validation.md)).
- `--test` — run the lowered model through pybindings and compare against
  eager outputs before writing the file. Requires the executorch Python package
  built with Vulkan (`CMAKE_ARGS="-DEXECUTORCH_BUILD_VULKAN=ON" ./install_executorch.sh -e`).
- `-fp16` — run fp32 tensors as fp16 internally.
- `-r <path>` — write an ETRecord, which links profiling events back to graph
  nodes.

## Custom models

Use the example script as a template. For faster iteration on a model whose
quantization or preprocessing is slow, save the quantized model with
`torch.export.save(exported_program, "model.pt2")` before lowering, then
iterate on lowering alone with `torch.export.load("model.pt2")`.

Make these only when requested:

- Save a `.pt2` model file after quantization but before ExecuTorch lowering.
- If bundled correctness testing is needed and the model calibrates quantization
  on a real dataset, save input tensors for up to 5 test cases from the
  calibration dataset and generate a bundled program (`.bpte`) with them.

## Export Failures

- If the export fails after a slow quantization step, save the `.pt2` (see
  above) so later attempts skip it.
- To find the root cause, add debug prints in
  `backends/vulkan/vulkan_preprocess.py`, `backends/vulkan/utils.py`, or the
  passes under `backends/vulkan/_passes/`.

## Analyzing Lowering

After a successful export, parse the export logs for:

- **Operators not lowered to Vulkan**, and why.
- **Inserted layout transitions.** Cross-reference
  `backends/vulkan/op_registry.py` to see whether an operator could avoid a
  transition by supporting more storage types or memory layouts. For deeper
  analysis, add debug logging to
  `backends/vulkan/_passes/tag_memory_meta_pass.py` and re-run the export.

Unsupported operators and avoidable transitions are operator implementation
work (see `etvk-oss-implement-optimize-operator-kb`).

## Artifacts

Typical export artifacts:

- `<model>_vulkan.pte` — ExecuTorch model file.
- `<model>_vulkan.bpte` — model with bundled test cases, only when bundled
  correctness testing is needed.
