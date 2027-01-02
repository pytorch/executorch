<!--
Copyright 2026 Arm Limited and/or its affiliates.

This source code is licensed under the BSD-style license found in the
LICENSE file in the root directory of this source tree.
-->

# ExecuTorch Arm&reg; Backend

This subtree contains the Arm&reg; Backend implementation for ExecuTorch.
It supports multiple targets using a common infrastructure, that lowers
PyTorch models to a TOSA representation. This representation is used to
deploy to the following targets:

- **Arm&reg; Ethos&trade;-U55/65/85** - Compiled using the Ethos-U Vela compiler.
- **VKML using VGF Format, for ML extensions for Vulkan®** – a format containing SPIR-V™ ML operators for Vulkan Machine Learning (VKML) devices.

The backend provides an ahead-of-time (AOT) flow, that produces a PTE file for your
chosen target. The AOT flow supports the following development operating systems:

- Linux aarch64
- Linux x86_64
- macOS&trade; with Apple&reg; Silicon

In addition, the following deployment paths are supported by this backend:

- Bare metal build of a reference runtime for Arm&reg; Cortex&reg;-M with Ethos-U acceleration:
  - Full testing is available in tree using Corstone&trade; Fixed Virtual Platforms (FVP).
- Linux target support for VGF capable targets, using the executor_runner.

More information on TOSA can be found here: https://github.com/arm/tosa-specification.

## Public API Boundary

The Arm backend public Python API is the set of symbols tracked in
`backends/arm/public_api_manifests/api_manifest_running.toml`. Other modules,
helpers, scripts, and directory layouts in this subtree are implementation
details and may change without deprecation.

In particular, `backends/arm/tosa` contains shared lowering implementation for
Arm backends. It is not a stable public package except for symbols explicitly
listed in the public API manifest. Prefer the target-specific public APIs in
`executorch.backends.arm.ethosu` and `executorch.backends.arm.vgf` for
application code.

## Directory Layout

Below is an overview of the key folder and files in this directory:

```
backends/arm/
│
├── _passes/                       # Graph transformation passes
│   ├── arm_pass_manager.py        # Defines ordering of graph transformations
│   └── *_pass.py                  # Graph transformation implementation
│
├── common/                        # Common functionality used across the backend
│
├── debug/                         # Debugging schema and functionality
│
├── ethosu/                        # Implementations of EthosUPartitioner and EthosUBackend
│
├── operator_support/              # Checks if operators can be partitioned
│
├── operators/                     # ATen → TOSA serialization
│   ├── node_visitor.py            # Defines base class for ATen → TOSA node visitors
│   └── op_*.py                    # Lowering implementations for individual operators
│
├── quantizer/                     # Quantization-related logic
│   ├── arm_quantizer.py           # EthosUQuantizer and VGFQuantizer definitions
│   └── quantization_annotator.py  # Defines how operators are annotated for quantization
│
├── runtime/                       # Backends for running inference on target devices
│   ├── EthosUBackend.cpp          # Common Ethos-U backend implementation
│   ├── EthosUBackend_CoreDriver.cpp
│   ├── EthosUBackend_LinuxDriver.cpp
│   └── VGFBackend.cpp
│
├── scripts/                       # Auxiliary build, dependency installation and utility scripts
│
├── test/                          # Unit tests for the backend
│   ├── ops/                       # Operator level unit tests
│   ├── models/                    # Model level unit tests
│   └── tester/                    # Testing harnesses and utilities
│
├── tosa/                          # Shared TOSA backend implementation and dialect
│
└── vgf/                           # Implementations of VgfPartitioner and VgfBackend
```

### Ethos-U runtime drivers

The common `EthosUBackend.cpp` runtime is paired with one driver-specific
implementation:

- `EthosUBackend_CoreDriver.cpp` calls the Ethos-U core driver directly for
  bare-metal (no-OS) and RTOS targets. CMake selects it when
  `EXECUTORCH_BUILD_ARM_BAREMETAL` is enabled.
- `EthosUBackend_LinuxDriver.cpp` uses the Ethos-U Linux userspace and kernel
  driver stack. CMake selects it when `EXECUTORCH_BUILD_ARM_ETHOSU_LINUX` is
  enabled.

The two implementations provide the same internal platform hooks and are
mutually exclusive in a build.

## Building

The Arm backend can be built using the following command:

```
./install_executorch.sh
```

**NOTE:** While developing, it can be convenient to use `./install_executorch.sh --editable`, which creates an editable installation of ExecuTorch.

### Target-specific setup and build

Pick one of the target flows below. Each flow has a one-time setup step and a build command.

### Baremetal (Ethos-U) workflow

Builds ExecuTorch runtime libraries for Cortex-M with Ethos-U acceleration.

Setup:

```
./examples/arm/setup.sh --i-agree-to-the-contained-eula
```

Build:

```
./backends/arm/scripts/build_executorch.sh
```

### VGF (Vulkan ML extensions) workflow

Setup:

```
./examples/arm/setup.sh --disable-ethos-u-deps --enable-mlsdk-deps
```

This is the default setup path and installs the MLSDK components from pip.
Developers who need local source builds can use:

```
./backends/arm/scripts/setup-mlsdk-from-source.sh
```

The current flow lowers to TOSA and converts to VGF for use in external projects,
so the `executor_runner` is not typically used here.

### Planned Ethos-U delegate scratch

In Python, set
`EthosUCompileSpec("ethos-u55-128", plan_delegate_scratch=True)` before creating
an `EthosUPartitioner`. The `backends/arm/scripts/aot_arm_compiler.py` script
exposes the same option as `--plan-delegate-scratch` when exporting for an
Ethos-U target with delegation enabled.

With `plan_delegate_scratch=True`, Vela's scratch requirement is included in AOT
memory planning. With `False` (the default), the core-driver runtime allocates
scratch from the temporary allocator for each delegate execution. Planned scratch
works with ordinary memory planning and does not enable shared scratch IO planning.
The option is independent of `--direct_drive` and Vela's separate IO regions.
Use planned scratch with the bare-metal/RTOS core-driver runtime. Linux Direct
Drive can load the same PTE, but allocates its own scratch, warns that the planned
scratch reservation is unused, and leaves that reservation allocated in the host
arena.

#### Direct I/O memory planning

To place compatible delegate inputs and outputs inside planned scratch, enable
`plan_delegate_scratch` and select `EthosUMemoryPlanning` when converting the
lowered program to ExecuTorch:

```python
from executorch.backends.arm import EthosUCompileSpec

compile_spec = EthosUCompileSpec("ethos-u55-128", plan_delegate_scratch=True)
```

Use this compile spec in the quantization and lowering flow described below.
When converting the resulting `edge_program`, select the memory planner:

```python
from executorch.backends.arm._passes import EthosUMemoryPlanning
from executorch.exir import ExecutorchBackendConfig

executorch_program = edge_program.to_executorch(
    config=ExecutorchBackendConfig(memory_planning_pass=EthosUMemoryPlanning())
)
```

The pass compares arena sizes with ordinary planning using the same declared
scratch. By default, each arena may grow by at most 1%, capped at 1 KiB.
Configure these limits with `max_arena_growth_percent` and
`max_arena_growth_bytes` on `EthosUMemoryPlanning`; both limits apply to each arena.
Set either limit to zero to disallow arena growth. If placement is
invalid or exceeds that allowance, the pass uses ordinary planning and keeps
delegate scratch planned. The fallback therefore does not require temporary
allocation of delegate scratch on the core-driver runtime. The `baseline_algo`
argument selects the ordinary allocator used for comparison and fallback;
by default it uses ExecuTorch's ordinary allocator suite. `EthosUMemoryPlanning`
configures the standard `MemoryPlanningPass` with `EthosUPreferredAlgorithmSuite`
and verifies storage overlap regardless of the logging level. The suite compares
largest-owner-first and scratch-first placements, checks both growth limits for
every arena, then selects the eligible direct I/O plan with the smallest total
arena size. If supplied, `alignment` must be a positive multiple of 16 bytes.

Enable the planner's INFO logger before calling `to_executorch()` to get an
optional memory planning report:

```python
import logging

logging.basicConfig(level=logging.WARNING)
logging.getLogger(
    "executorch.backends.arm._passes.ethosu_direct_io_pass"
).setLevel(logging.INFO)
```

The report shows ordinary and candidate arena sizes, the selected strategy, and
why candidates were rejected. Arena sizes are in bytes, indexed by memory ID.
Each graph being planned has its own report. For example:

```text
Memory planning for GraphModule: ordinary arena sizes=[0, 20480] bytes
direct I/O (largest-first): arena sizes=[0, 20480] bytes
direct I/O (scratch-first): arena sizes=[0, 20480] bytes
Selected direct I/O (largest-first): arena sizes=[0, 20480] bytes
Scratch placement: 2/2 attempted tensors placed; declared delegate scratch remains planned
```

The denominator counts unique, memory-planned I/O tensors checked for scratch
compatibility, including those rejected by the compatibility checks. Tensors
excluded by the allocation policy or input-sharing rules, and delegates without
a supported scratch layout, are not attempted. A tensor passed between delegates
is counted once. The numerator counts attempted tensors that retain the proposed
scratch owner and offset in the final plan, including existing scratch aliases
preserved on fallback. At DEBUG level, the logger also shows details of invalid
candidate placements.

This option controls AOT placement. Avoiding runtime copies also requires the
runtime's direct I/O support. Setting `plan_delegate_scratch=True` alone does
not select this pass. Selecting `EthosUMemoryPlanning` without declaring planned
scratch logs a warning for each affected Ethos-U delegate and uses ordinary
planning for those delegates. The warning identifies `plan_delegate_scratch=True`
as the required compile option.

The pass supports delegates whose inputs and outputs are inside Vela's scratch
region. This includes COP1 and COP2 layouts without separate I/O regions.
Delegates with separate I/O regions use ordinary planning.

### Compiling models with the Python API

Use the Python API as the primary way to compile your own models. It lets you
keep model construction, export inputs, quantization, custom passes, and artifact
generation in your application code. The `aot_arm_compiler.py` script is useful
for simple examples and smoke tests, but production code should call the
ExecuTorch and Arm backend APIs directly.

The delegated Python API flow is:

1. Prepare the model and representative example inputs.
2. Create a target-specific Arm compile spec.
3. Export the model with `torch.export.export`.
4. Optionally quantize with the target-specific Arm quantizer and re-export the
   quantized graph.
5. Create the matching Arm partitioner from the compile spec.
6. Lower with `to_edge_transform_and_lower`.
7. Convert to an ExecuTorch program and save the PTE file.

For complete examples of that flow, including quantization and target-specific
compile specs, see:

- [Arm Ethos-U tutorial](../../docs/source/backends/arm-ethos-u/tutorials/ethos-u-getting-started.md)
- [Arm VGF tutorial](../../docs/source/backends/arm-vgf/tutorials/vgf-getting-started.md)
- [Arm Cortex-M backend overview](../../docs/source/backends/arm-cortex-m/arm-cortex-m-overview.md)
- [Ethos-U porting guide](../../examples/arm/ethos-u-porting-guide.md)

Additional examples are available in `examples/arm`.

#### Fast model operator-support pre-check

For a quick pre-backend operator-list comparison before running the full Arm
export and backend toolchain, use `backends/arm/scripts/check_model_support.py`.
The script exports the model to ATen and compares operators visible in the
`torch.export` graph with the generated support table committed in the
**current checkout**.

It uses the same external-model convention as `aot_arm_compiler.py`: the model
file defines `ModelUnderTest` and `ModelInputs`, with optional `ModelKwargs`.
Choose the backend with `--backend vgf`, `--backend u55`, or `--backend u85`:

```bash
python backends/arm/scripts/check_model_support.py \
  --backend u85 \
  --model examples/arm/example_modules/add.py
```

The backend tables used by the checker are:

- VGF: `docs/source/backends/arm-vgf/VGF_op_support.md`
- Ethos-U55: `docs/source/backends/arm-ethos-u/U55_op_support.md`
- Ethos-U85: `docs/source/backends/arm-ethos-u/U85_op_support.md`

A small demo deliberately combines table-matched operators with `torch.sort`,
which is not in these support lists at the time the example is added:

```bash
python backends/arm/scripts/check_model_support.py \
  --backend u85 \
  --model backends/arm/scripts/examples/fast_model_support_demo.py
```

The expected result is inconclusive rather than a hard backend rejection:

```text
Unmatched pre-backend export operators (1):
  - torch.sort [torch.ops.aten.sort.default]

Result: INCONCLUSIVE
```

**Important:** A `PASS` only means that no operator-list gap was found in the
pre-backend export graph. It does **not** guarantee that the model is supported
end to end: the fast checker does not validate shapes, ranks, dtypes,
quantization configuration, operator attributes, partitioning constraints,
backend compiler constraints, memory requirements, or runtime behavior.

`INCONCLUSIVE` means that one or more operators visible in the pre-backend
`torch.export` graph are absent from the generated support table. This is not a
definitive unsupported result because normal ExecuTorch/Arm lowering may
decompose, rewrite, canonicalize, or remove those operators before backend
support checking. Known export-only infrastructure operators, such as
`aten._assert_tensor_metadata.default`, are ignored when they are known to be
removed before backend lowering.

#### Export recipes

An `ExportRecipe` bundles those steps for a target, so a standard export needs
no compile spec, quantizer or partitioner of its own. Each recipe carries the
settings its target expects:

```python
from executorch.backends.arm.recipes.arm_recipe_types import ArmRecipeType
from executorch.export import export, ExportRecipe

session = export(
    model=model,
    example_inputs=[example_inputs],
    export_recipe=ExportRecipe.get_recipe(ArmRecipeType.ETHOS_U55_INT8),
)
session.save_to_pte("model")
```

The recipe quantizes the model, so pass `example_inputs` that are representative
of real data; they are used to calibrate.

Available recipes:

| Recipe | Target |
| --- | --- |
| `ETHOS_U55_INT8`, `ETHOS_U65_INT8`, `ETHOS_U85_INT8` | Ethos-U NPUs, int8 |
| `TOSA_FP`, `TOSA_INT8`, `TOSA_A16W8` | TOSA, for testing without hardware |
| `VGF_FP`, `VGF_INT8` | VGF, for the ML SDK for Vulkan |

The Ethos-U recipes accept `macs`, `system_config`, `memory_mode`,
`extra_flags` and `config_ini`, matching the corresponding Vela options:

```python
ExportRecipe.get_recipe(ArmRecipeType.ETHOS_U85_INT8, macs=512)
```

`macs` is validated against the accelerator configurations the installed Vela
accepts, so an unsupported count fails at recipe construction rather than during
compilation.

Reach for the step-by-step flow above when a recipe does not fit -- a custom
quantization scheme, extra passes, or a compile spec the recipe does not expose.

#### TopK support

The `to_edge_transform_and_lower` flow handles supported `torch.topk` calls
automatically. Supported configurations are:

- FP16 or FP32 input with positive static shape `[T, E]`, where
  `E <= 2^31 - 1`.
- Constant `1 <= K <= min(4, E)`, `dim=-1` or `dim=1`, `largest=True`, and
  `sorted=True`.
- The TOSA FP profile for K=1, or FP+INT for K>1. The scores remain
  floating-point in both cases.

**Input scores must be finite.** This condition is not checked at runtime;
non-finite scores can produce incorrect results without triggering automatic
fallback. Equal scores are selected in increasing index order, so tied indices
may differ from PyTorch's results. Dynamic shapes or K, BF16, and quantized TopK
are unsupported.

### Direct Drive (experimental, Ethos-U85 on Linux) workflow

Direct Drive enables execution on Ethos-U85 via the Linux driver stack.

Driver stack (Linux) and API:

```
https://gitlab.arm.com/artificial-intelligence/ethos-u/ethos-u-linux-driver-stack
```

An FVP with Linux is available for Direct Drive, but it must be built and run
manually. See:

```
https://corstone1000.docs.arm.com/en/corstone1000-2025.12/
```

Setup:

```
./examples/arm/setup.sh --i-agree-to-the-contained-eula --target-toolchain linux-musl --fvp corstone1000
source ./examples/arm/arm-scratch/setup_path.sh
```

Build:

```
./backends/arm/scripts/build_executorch.sh \
  --toolchain=aarch64-linux-musl-gcc \
  --build_type=Debug
```

Note: setup selects the linux-musl toolchain and the Corstone-1000 FVP, which is
not installed by default; build uses the aarch64-linux-musl GCC toolchain name.

If your Yocto image enables the dropbear SSH server, you can copy the
`executor_runner` binary into the running FVP via scp:

```
scp -P 2222 arm_test/cmake-out/executor_runner root@127.0.0.1:/tmp/
```

#### Direct Drive model (PTE) workflow

For a quick test with the example `add` model,
`aot_arm_compiler.py` can be used:

```
python3 -m backends.arm.scripts.aot_arm_compiler \
  --model_name examples/arm/example_modules/add.py \
  --delegate \
  --quantize \
  --target ethos-u85-256 \
  --direct_drive
```

For production use, the Python API described in
[Compiling models with the Python API](#compiling-models-with-the-python-api)
should be used. Use an Ethos-U85 target and set the Direct Drive `extra_flags` when creating the `EthosUCompileSpec`:

```python
compile_spec = EthosUCompileSpec(
    target="ethos-u85-256",
    extra_flags=["--separate-io-regions", "--cop-format=COP2"],
)
```

Then save the generated program as e.g. `model.pte` or
update the copy and run commands below to match your output file name.

Copy the `executor_runner` binary and the generated PTE file to the running FVP:

```
scp -P 2222 arm_test/cmake-out/executor_runner model.pte root@127.0.0.1:/tmp/
```

Run the model on the FVP:

```
ssh -p 2222 root@127.0.0.1 -t "/tmp/executor_runner -model_path /tmp/model.pte -num_executions 1"
```

## Testing

There are two approaches for running the tests for the Arm backend. This section will explain these two approaches:

### Using test_arm_backend.sh

The backend provides a script `backends/arm/test/test_arm_backend.sh`, which is used in the `trunk` CI workflow.
This approach is useful for checking your change against this workflow on your own machine.
These scripts also install the necessary dependencies to run the tests.
Below is an overview of some of the testing options this script provides:

| Command                                              | Description                                                  |
| ---------------------------------------------------- | ------------------------------------------------------------ |
| `test_arm_backend.sh test_buck_declarations`         | Checks changed Arm Python Buck declarations without Arm tool setup. |
| `test_arm_backend.sh test_pytest_ops_no_target`    | Runs operator unit tests for non-target specific use-cases.  |
| `test_arm_backend.sh test_pytest_models_no_target` | Runs model unit tests for non-target specific use-cases.     |
| `test_arm_backend.sh test_pytest_ops_tosa`         | Runs operator unit tests for TOSA specific use-cases.        |
| `test_arm_backend.sh test_pytest_models_tosa`      | Runs model unit tests for TOSA specific use-cases.           |
| `test_arm_backend.sh test_run_tosa`                | Runs end-to-end unit tests for TOSA specific use-cases.      |
| `test_arm_backend.sh test_pytest_ops_ethos_u55`    | Runs operator unit tests for Ethos-U55 specific use-cases.   |
| `test_arm_backend.sh test_pytest_models_ethos_u55` | Runs model unit tests for Ethos-U55 specific use-cases.      |
| `test_arm_backend.sh test_run_ethos_u55`           | Runs end-to-end unit tests for Ethos-U55 specific use-cases. |
| `test_arm_backend.sh test_pytest_ops_ethos_u85`    | Runs operator unit tests for Ethos-U85 specific use-cases.   |
| `test_arm_backend.sh test_pytest_models_ethos_u85` | Runs model unit tests for Ethos-U85 specific use-cases.      |
| `test_arm_backend.sh test_run_ethos_u85`           | Runs end-to-end unit tests for Ethos-U85 specific use-cases. |
| `test_arm_backend.sh test_pytest_ops_vkml`         | Runs operator unit tests for VKML/VGF specific use-cases.    |
| `test_arm_backend.sh test_pytest_models_vkml`      | Runs model unit tests for VKML/VGF specific use-cases.       |
| `test_arm_backend.sh test_run_vkml`                | Runs end-to-end unit tests for VKML/VGF specific use-cases.  |
| `test_arm_backend.sh test_model_smollm2_135M_ethos_u85`      | Runs smollm2_135M for Ethos-U85 specific use-cases.                          |
| `test_arm_backend.sh test_ootb_tests_ethos_u`      | Runs out-of-the-box tests for Ethos-U.                       |
| `test_arm_backend.sh test_ootb_tests_tosa`         | Runs out-of-the-box tests for TOSA.                          |
| `test_arm_backend.sh test_ootb_tests_vgf`          | Runs out-of-the-box tests for VKML/VGF.                      |
| `test_arm_backend.sh test_deit_e2e_ethos_u`        | Runs DEiT end-to-end tests on Ethos-U.                       |
| `test_arm_backend.sh test_smaller_stories_llama_tosa` | Runs Llama model tests for TOSA.                          |
| `test_arm_backend.sh test_smaller_stories_llama_vkml` | Runs Llama model tests for VKML/VGF.                      |
| `test_arm_backend.sh test_runtime_ethos_u`       | Runs runtime tests for Ethos-U specific targets    |

For more information, please refer to the `backends/arm/test/test_arm_backend.sh` script.

### Using pytest

The Arm backend uses `pytest` to run the unit test suite in `backends/arm/test`.
This option offers flexibility, allowing a specific test or a particular subset of the testsuite to be run.
Below provides some examples of how to use it:

- To run all the unit tests run the following command:

  ```
  pytest -v -n auto backends/arm/test/
  ```

- To run a specific test in a file:

  ```
  pytest -v backends/arm/test/ops/test_add.py -k test_add_tensor_tosa_INT_3
  ```

#### Testing Dependencies

Some tests, with `u55`, `u85` and `vgf` in the name require external dependencies to run if you use `pytest`:

- When a test contains `u55` or `u85`, you must run the following to setup the executor_runner:
  ```
  ./backends/arm/scripts/build_executorch.sh
  ./backends/arm/test/setup_testing.sh
  ```
- When a test contains `vgf`, you must run the following to install the ML SDK:
  ```
  ./backends/arm/scripts/build_executorch.sh
  ./backends/arm/test/setup_testing_vkml.sh
  ```

In addition, some model tests in the Arm backend require third-party libraries or packages.
To run these tests, install the required dependencies directly:

```
bash backends/arm/scripts/install_models_for_test.sh
```

Installing model test dependencies is a standalone process. The script installs
only the dependencies needed for model tests, skipping all other setup
procedures.

### Buck2 CI coverage

The GitHub Buck2 job builds the Vela parser C++ tests once and runs each case in a
separate process, so a test cannot depend on runtime initialization by an earlier
case. A separate OSS-only test main leaves runtime initialization to the fixture;
CMake and internal builds retain their normal entrypoints. The runner attempts every
case and reports all failures before exiting. With the
revision-pinned Buck2 on your `PATH`, run this check from the repository root:

```bash
bash .ci/scripts/unittest-arm-buck2.sh
```

The separate **test-arm-backend-buck-declarations** job checks Python library and
test dependencies throughout `backends/arm/`, plus registration of tests under
`backends/arm/test/`. It runs on every PR because changes outside Arm can affect
providers used by these libraries. It requires only Git and Python 3, without Arm
tool setup or third-party Python packages:

```bash
backends/arm/test/test_arm_backend.sh test_buck_declarations
```

By default, local runs compare tracked working-tree files against `HEAD^`, including
staged additions and unstaged edits. Untracked scratch files are ignored; stage new
files with `git add` to include them. To check a change spanning several commits,
set `BASE_REVISION` to the commit before your change:

```bash
BASE_REVISION=<base-commit> backends/arm/test/test_arm_backend.sh test_buck_declarations
```

GitHub pull requests check the merged PR tree against its first parent (the target
branch), using the default merge ref and a checkout depth of two. This catches a
PR that relies on a provider the target branch has removed. Pushes use the previous
commit from the event, fetching that revision if needed. Manual runs and new
branches use `HEAD^`. The job has a 15-minute timeout. Declaration checks are
excluded from the `all` suite because they need a change-specific baseline. The
checker, entrypoint and runner self-tests run in the existing Python unittest jobs;
the declaration entrypoint does not run them again.

This static check follows supported in-repository Python library and test
declarations, including per-test conditional dependencies and transitive edges.
Dependency checks use the public OSS branch. They do not infer the contents of
private targets such as `arm_tester_fb`, and do not validate internal-only
dependencies. Registration counts test targets emitted in either runtime branch;
an unused `test_files` list does not register tests. Static loops, membership
conditions, `continue`, `break`, `return`, and list `append`/`extend` operations are
modeled. Unsupported expressions retain the full expression and referenced static
values in diagnostics, while known additive operands remain available.

Findings are compared against the base revision after loading the same reachable
packages in both snapshots. Existing findings do not fail the job; making an
existing dependency gap provable does not reintroduce it as a new failure. New
confirmed missing dependencies, gaps for Arm modules despite unresolved external
targets, and lost source ownership fail the check. Unsupported syntax is reported
as a warning, without cascading import failures from a rule's unknown dependency
expression. An unsupported construct that makes test registration uncertain is an
error. A surviving previously registered test losing registration is also an error;
new or renamed unregistered tests are warnings. Adding an OSS test therefore does
not require adding it to Meta's internal list. The diagnostics describe the
unsupported construct and its declaration file so contributors can extend the
model without having to rewrite valid Buck code solely for this check.

Arm backend contributors maintain this checker and the regression tests in
`.ci/scripts/tests/test_arm_buck_*.py`. Moving Arm Python tests onto the public
runtime wrapper would allow Buck2 queries to replace this limited static analysis.
The checker does not run Meta's internal Python Buck tests or validate third-party
dependencies. Those tests remain necessary for full packaged-test coverage.

## Using git hooks

The repo-wide pre-commit hook (lintrunner + torch_pin sync) is installed automatically
by `./install_executorch.sh`. To install the Arm-specific pre-push hook (license checks,
commit message format, docgen):

```
cp backends/arm/scripts/pre-push .git/hooks/
```

## Notes on model specific and optional passes

The current TOSA version does not support int64. However, int64 is commonly used in many models. In order to lower the operators with int64 inputs and/or outputs to TOSA, a few passes have been developed to handle the int64-related issues. The main idea behind these passes is to replace the uses of int64 with int32 where feasible.

- For floating-point models, these passes need to run very early in the lowering process and can be passed in to the to_edge_transform_and_lower() function call as an optional parameter. Also pass `compile_config=EdgeCompileConfig(_check_ir_validity=False)`, as the Arm tools do: these passes can leave a `cat` or `stack` with both int64 and int32 inputs, which the edge dialect check rejects.
- For quantized models, these transformations will be automatically handled during annotation before the export stage.

List of model specific and optional passes:

- ConvertInt64ConstOpsToInt32Pass
  - Functionalities:
    - Rewrites constant-producing ops that output int64 to instead output int32, when values are within int32 bounds.
  - Supported Ops:
    - `torch.full`, `torch.arange`, `torch.eye`, `torch.linspace`, `torch.tensor`
  - Example usage:
    - backends/arm/test/models/stable_diffusion/test_CLIPTextModelWithProjection.py
    - backends/arm/test/models/stable_diffusion/test_T5EncoderModel.py

- ConvertInt64OutputOpsToInt32Pass
  - Overview:
    - Rewrites or removes operations that produce int64 outputs, converting them to int32 where possible.
    - Overflow checks are applied selectively; for ops without such checks, users need to ensure values fit within the int32 range.
  - Functionalities:
    1. Handling casting to int64:
       - (1) int32 -> int64:
         - Removes the cast and redirect uses of int64 to int32
       - (2) other types -> int64:
         - Rewrites the cast to other types -> int32
       - Supported Ops:
         - torch.ops.aten.to.\[dtype|dtype_layout\]
         - exir_ops.edge.dim_order_ops.\_to_dim_order_copy.default
    2. Post-process argmax and argmin outputs:
       - Converts only downstream paths whose statically inferred values remain
         within the int32 range.
       - Leaves unsafe direct consumers on int64 and inserts int64 boundary
         casts where converted paths reach unsafe consumers or model outputs.
       - Supported Ops:
         - torch.ops.aten.argmax.default
         - exir_ops.edge.aten.argmax.default
         - torch.ops.aten.argmin.default
         - exir_ops.edge.aten.argmin.default
    3. Post-process TopK indices:
       - Applies the same range-safe path conversion to `getitem(topk, 1)`.
       - Leaves `getitem(topk, 0)` values and unsafe direct consumers unchanged.
       - Inserts int64 boundary casts where converted paths reach unsafe
         consumers or model outputs.
       - Keeps gather indices int64 so an undelegated gather remains valid.
       - Prepares supported static TopK for delegation with int32 indices,
         preserving int64 model outputs and consumers that require int64.
       - For TopK configurations that cannot be delegated, downstream index
         operations can still use int32 where range analysis proves it safe.
       - Supported Ops:
         - torch.ops.aten.topk.default
         - exir_ops.edge.aten.topk.default
  - Example usage:
    - (Functionality 1) backends/arm/test/models/stable_diffusion/test_T5EncoderModel.py
    - (Functionality 2) backends/arm/test/models/stable_diffusion/test_CLIPTextModelWithProjection.py

- InsertInt32CastsAfterInt64PlaceholdersPass
  - Functionalities:
    - Inserts an int64 -> int32 cast immediately after each int64 placeholder (graph input).
    - Redirects all uses of each int64 placeholder to its int32 cast output.
    - Inserts local int32 -> int64 casts at call sites where an operator requires int64 inputs, e.g. `torch.nn.functional.one_hot`
  - Pass ordering:
    - When used with `ConvertInt64ConstOpsToInt32Pass` and `ConvertInt64OutputOpsToInt32Pass`, run this pass last.
    - Rationale: Those passes may cause retracing to re-infer some int64 placeholders as int32. Running this pass last casts only inputs that remain int64, minimizing inserted casts.
  - Example usage:
    - backends/arm/test/models/test_llama.py
    - backends/arm/test/models/stable_diffusion/test_CLIPTextModelWithProjection.py
    - backends/arm/test/models/stable_diffusion/test_T5EncoderModel.py

- ToDevicePass
  - This is a utility for moving an already-quantized or already-decomposed GraphModule to another device.
  - it is intended to be used immediately before rerunning / retracing / torch.export.export(...)
  - Functionalities:
    - Calls `.to(device)` on the GraphModule and rewrites explicit `device=` kwargs on `call_function` nodes to a user-specified device.
    - Useful when manually moving an already-quantized or already-decomposed graph module to another device for validation, since some constant-producing nodes may still carry an export-time device kwarg.
  - Example usage:
    - `from executorch.exir.passes import ToDevicePass`
    - `graph_module = ToDevicePass("cpu")(graph_module).graph_module`
    - backends/arm/test/misc/test_post_quant_device_switch.py

## Profiling of VGF Backend

VGF profiling now emits both host-side ExecuTorch event tracer ranges and Vulkan timestamp-query measurements. The host ranges split init into `VGF_INIT_*` phases, including `VGF_INIT_CREATE_DATA_GRAPH_PIPELINE`, and split execute into `VGF_COPY_INPUTS`, `VGF_QUEUE_SUBMIT`, `VGF_QUEUE_WAIT_IDLE`, `VGF_TIMESTAMP_QUERY_READBACK`, `VGF_DISPATCH_AND_WAIT`, and `VGF_COPY_OUTPUTS`. Vulkan timestamp queries are inserted into the recorded VGF command buffer around `vkCmdDispatchDataGraphARM()`, producing `VGF_DATA_GRAPH_DEVICE_TIME`, which measures device-side elapsed time for the submitted data-graph command buffer region. To collect a profile, build the VGF runner with event tracing enabled, run the model with an ETDump path, then convert the ETDump to Chrome trace JSON:

```bash
mkdir -p etdumps traces

./cmake-out-vgf/executor_runner \
  --model_path vgf_mobilenetv2_out/mobilenet_v2_vgf_int8.pte \
  --num_executions 10 \
  --etdump_path ./etdumps/vgf_timestamps.etdp \
  --print_output none

python ./backends/arm/scripts/etdump_to_chrome_trace.py \
  --etdump_path ./etdumps/vgf_timestamps.etdp \
  --output ./etdumps/vgf_timestamps_trace.json
```

Open the result in Chrome by navigating to `chrome://tracing`, selecting **Load**, and choosing `./traces/vgf_timestamps_trace.json`. The key fields to inspect are `VGF_INIT_CREATE_DATA_GRAPH_PIPELINE` for pipeline creation/init cost, `VGF_QUEUE_SUBMIT` and `VGF_QUEUE_WAIT_IDLE` for host-side submission/wait overhead, and `VGF_DATA_GRAPH_DEVICE_TIME` for device-side data-graph execution time.

VGF profiling can emit optional Vulkan timestamp-query measurements. Vulkan timestamp queries are controlled by the `EXECUTORCH_VGF_ENABLE_TIMESTAMP_QUERIES` environment variable. Set it to `1` to insert timestamp queries into the recorded VGF command buffer around `vkCmdDispatchDataGraphARM()`. When enabled, the backend emits `VGF_DATA_GRAPH_DEVICE_TIME`, which measures device-side elapsed time for the submitted data-graph command buffer region. If `EXECUTORCH_VGF_ENABLE_TIMESTAMP_QUERIES` is unset or set to `0`, only host-side ExecuTorch event tracer ranges are collected and no Vulkan timestamp-query readback is performed. Note that the timestamp-query measurements will be printed out and not included into `.etdp`.

So, in this case the command is:

```bash
EXECUTORCH_VGF_ENABLE_TIMESTAMP_QUERIES=1 \
./cmake-out-vgf/executor_runner \
  --model_path vgf_mobilenetv2_out/mobilenet_v2_vgf_int8.pte \
  --num_executions 10 \
  --etdump_path ./etdumps/vgf_timestamps.etdp \
  --print_output none
```

## Help & Improvements

If you have problems or questions, or have suggestions for ways to improve the Arm backend, please reach out
to the Arm team developing this backend, or create an issue on [here](https://www.github.com/pytorch/executorch/issues) and add the "partner: arm" label.

## Further documentation

See [Generating operator support documentation](scripts/docgen/README.md)
for generation commands, coverage checks, and CI troubleshooting.
