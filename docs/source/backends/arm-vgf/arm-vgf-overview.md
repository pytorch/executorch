# Arm VGF Backend

The Arm&reg; VGF backend is the ExecuTorch solution for lowering PyTorch models to VGF compatible hardware.
It leverages the TOSA operator set and the [ML SDK for Vulkan&reg;](https://github.com/arm/ai-ml-sdk-for-vulkan?tab=readme-ov-file) to produce a .PTE file.
The VGF backend also supports execution from a .PTE file and provides functionality to extract the corresponding VGF file for integration into various applications.

## Features

- Wide operator support for delegating large parts of models to the VGF target.
- A quantizer that optimizes quantization for the VGF target.

## Target Requirements

The target system must include ML SDK for Vulkan and a Vulkan driver with Vulkan API >= 1.3.

## Development Requirements

```{tip}
All requirements can be downloaded using `examples/arm/setup.sh --enable-mlsdk-deps --disable-ethos-u-deps` and added to the path using
`source examples/arm/arm-scratch/setup_path.sh`
```

```{note}
Python 3.12 is the reference and recommended minimum for the ML SDK VGF flow. ExecuTorch itself supports a broader Python range, so VGF users on older interpreters receive a preflight warning rather than a package-level installation failure.
```

For the AOT flow, compilation of a model to `.pte` format using the VGF backend, the requirements are:
- [TOSA Serialization Library](https://gitlab.arm.com/tosa/tosa-tools) for serializing the Exir IR graph into TOSA IR.
- [ML SDK Model Converter](https://github.com/arm/ai-ml-sdk-model-converter) for converting TOSA flatbuffers to VGF files.

And for building and running your application using the generic executor_runner:
- [Vulkan API](https://www.vulkan.org) should be set up locally for GPU execution support.
- [ML Emulation Layer for Vulkan](https://github.com/arm/ai-ml-emulation-layer-for-vulkan) for testing on Vulkan API.

## Using the Arm VGF Backend

The [VGF Minimal Example](https://github.com/pytorch/executorch/blob/main/examples/arm/vgf_minimal_example.ipynb) demonstrates how to lower a module using the VGF backend.

The main configuration point for the lowering is the `VgfCompileSpec` consumed by the partitioner and quantizer.
To extract the VGF file for integration into applications without the ExecuTorch runtime, use `VgfCompileSpec.dump_intermediate_artifacts_to()`.  
The full user-facing API is documented below.

For static mutable buffers such as KV caches, set `alias_buffer_mutations=True`.
Eligible buffers must be zero-initialized `int8` or `float32` tensors whose reads and mutation
are contained in one delegated partition, and whose new value is not returned or
read outside that partition. The backend aliases each buffer's
input and mutation output to persistent VGF storage across invocations.
Input and mutation output must have matching shapes, dtypes, and layouts.
Use `VgfPartitioner(..., mutable_buffer_names={...})` to select exact buffer
names without internalizing other mutable state. This does not share state
between different delegates or methods.

```python
class VgfCompileSpec(tosa_spec: executorch.backends.arm.tosa.specification.TosaSpecification | str | None = None, compiler_flags: list[str] | None = None, emit_debug_info: bool = False, alias_buffer_mutations: bool = False)
```
Normalise inputs and populate the underlying Arm compile spec.

Args:
- **tosa_spec (TosaSpecification | str | None)**: TOSA specification to
        target. Strings are parsed via ``TosaSpecification.create_from_string``.
        Defaults to ``"TOSA-1.0+FP+INT+int4+int16+bf16"``.
- **compiler_flags (list[str] | None)**: Optional converter-backend flags.
- **emit_debug_info (bool)**: Preserve Model Converter debug information in
        the generated VGF and request best-effort provenance for ETRecord.
        Passing ``--emit-debug-info`` in ``compiler_flags`` also enables both.
        Defaults to ``False``.
- **alias_buffer_mutations (bool)**: Whether eligible mutable buffers should
        be delegated as persistent VGF state. Defaults to ``False``.

```python
def VgfCompileSpec.dump_debug_info(self, debug_mode: executorch.backends.arm.common.arm_compile_spec.ArmCompileSpec.DebugMode | list[executorch.backends.arm.common.arm_compile_spec.ArmCompileSpec.DebugMode] | None):
```
Dump debugging information into the intermediates path.

Args:
- **debug_mode (DebugMode | list[DebugMode] | None)**: The debug mode
        or modes to use for dumping debug information.

```python
def VgfCompileSpec.dump_intermediate_artifacts_to(self, output_path: str | None):
```
Set a path for dumping TOSA and PTE intermediate results.

Args:
- **output_path**: Path to dump intermediate results to.

```python
def VgfCompileSpec.set_pass_pipeline_config(self, config: executorch.backends.arm.common.pipeline_config.ArmPassPipelineConfig) -> None:
```
Set the configuration for the Arm pass pipeline.

Args:
- **config**: The custom ArmPassPipelineConfig to set.

```python
def VgfCompileSpec.validate_environment(self, build_dir: str | None = None, *, require_runtime_build: bool = False) -> 'VgfEnvironmentReport':
```
Run VGF environment preflight checks.

By default this validates only AoT/export prerequisites. Runtime and
source-build diagnostics are intentionally explicit in check_env.py.

Args:
- **build_dir**: Optional source-build CMake build directory or
        CMakeCache.txt path.
- **require_runtime_build**: If true, run source-build diagnostics instead
        of the default AoT check.

Returns:
- **VgfEnvironmentReport**: Structured check report.

Raises:
- **RuntimeError**: If any required check fails.



### Partitioner API

See [Partitioner API](arm-vgf-partitioner.md) for more information of the Partitioner API. <!-- @lint-ignore -->

### Source handles for compiled VGF operations

Generate an ETRecord and enable `VgfCompileSpec(emit_debug_info=True)` or
pass `--emit-debug-info` in `compiler_flags`. After loading the ETRecord,
call `get_delegate_partition_provenance(record)` from `executorch.devtools.etrecord`.
Use the method name and the partition's `instruction_id` to select a delegate.
Its `delegate_debug_map` maps `vgf/segment/<sequence index>/spirv/<result ID>`
to the originating Edge debug handles. These static identifiers are local to
the compiled delegate and may differ from runtime profiling IDs.

The zero-based sequence index distinguishes segments that reuse SPIR-V IDs.
A graph ID identifies an operation result. Model Converter must copy the
versioned TOSA location JSON into the `NonSemantic.Graph.DebugInfo.1`
DebugOperation name. For an embedded SPIR-V compute shader, a debug-only
OpString records the entry-point function ID.

The map uses existing Edge handles, including those inside delegated
`cond` branches and `while_loop` bodies. A fused operation can represent
multiple source operations. Several lowered operations can share a handle
when they implement one Edge operation, including its layout conversions.
For a custom grid sampler, the dispatch represents the operation. Its
padding, layout and output extraction helpers carry no separate attribution.

A shared operation that survives a rewrite keeps its own handle. An operation
eliminated entirely, such as a no-op, a constant folded at export, or a
slice that returns a partition input directly, may have no compiled operation
to identify.

Provenance is best effort. Compiler-generated helpers without known origins,
external shaders and source-text shaders may have no entry. If tagging fails,
export keeps the original shader. A missing `vgfpy` decoder or unreadable
debug records can leave the map empty. Export logs a warning and keeps the
compiled binary. Reading the map requires no intermediate files, so you can
omit `dump_intermediate_artifacts_to()`.

## Quantization

The VGF quantizer supports [Post Training Quantization (PT2E)](https://docs.pytorch.org/ao/main/pt2e_quantization/pt2e_quant_ptq.html)
and [Quantization-Aware Training (QAT)](https://docs.pytorch.org/ao/main/pt2e_quantization/pt2e_quant_qat.html).

Partial quantization is supported, allowing users to quantize only specific parts of the model while leaving others in floating-point.

For more information on quantization, see [Quantization](arm-vgf-quantization.md). <!-- @lint-ignore -->

## Runtime Integration

The VGF backend can use the default ExecuTorch runner. The steps required for building and running it are explained in the [VGF Backend Tutorial](tutorials/vgf-getting-started.md). <!-- @lint-ignore -->
The example application is recommended to use for testing basic functionality of your lowered models, as well as a starting point for developing runtime integrations for your own targets.

### Example: Image classification flow

[`examples/arm/image_classification_example_vgf`](https://github.com/pytorch/executorch/tree/main/examples/arm/image_classification_example_vgf)
contains a ready-to-run DeiT image classification pipeline for VGF targets.
The example README documents how to:

- Export the quantized INT8 weights via `model_export/export_deit.py`.
- Use the provided requirements file to install the ML SDK converter scripts
  and produce a `.pte` artifact.
- Build and launch the Vulkan-based runtime under `runtime/`, which loads the
  `.pte` alongside the generated VGF blob.

Following this walkthrough ensures you exercise the same lowering + runtime flow
described in the rest of this guide but with a concrete end-to-end sample.

## Reference

**→{doc}`/backends/arm-vgf/arm-vgf-partitioner` — Partitioner options.**

**→{doc}`/backends/arm-vgf/arm-vgf-quantization` — Supported quantization schemes.**

**→{doc}`/backends/arm-vgf/arm-vgf-troubleshooting` — Debug common issues.**

**→{doc}`/backends/arm-vgf/tutorials/vgf-getting-started` — Getting started tutorial.**

**→{doc}`/backends/arm-vgf/tutorials/vgf-vulkan-shared-android` — Share a Vulkan device on Android.**

**→{doc}`/backends/arm-vgf/tutorials/vgf-vulkan-operator-placement` — Choose and verify operator placement.**

**→{doc}`/backends/arm-vgf/VGF_op_support` — VGF supported operators.**

**→{doc}`/backends/arm-vgf/tutorials/vgf-dynamic-w8a8-quantization` — Dynamic W8A8 quantization tutorial.**

```{toctree}
:maxdepth: 2
:hidden:
:caption: Arm VGF Backend

arm-vgf-partitioner
arm-vgf-quantization
arm-vgf-troubleshooting
tutorials/vgf-getting-started
tutorials/vgf-vulkan-shared-android
tutorials/vgf-vulkan-operator-placement
VGF_op_support
tutorials/vgf-dynamic-w8a8-quantization
```
