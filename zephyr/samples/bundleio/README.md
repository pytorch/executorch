# BundleIO on Zephyr

[BundleIO](https://docs.pytorch.org/executorch/stable/bundled-io.html) stores a
compiled model, test inputs, and optional reference outputs in one `.bpte` file.
Use this sample to run repeatable checks on FVP or hardware, capture outputs,
and try new models without rebuilding the firmware.

Use your own model or another compatible ExecuTorch example model. This
walkthrough uses DS-CNN to show the export-to-execution flow, with **untrained
weights and synthetic inputs** for checking execution and numerical agreement.
For a smaller smoke test, use `--model_name add` in the export command.

## Setup

Follow the [Zephyr setup guide](../../README.md) and activate your ExecuTorch
Python environment. If ExecuTorch is in your west manifest, run this from
the west workspace root:

```sh
export ET="$(realpath "$(west list executorch -f '{abspath}')")"
export ZEPHYR_BASE="$(realpath "$(west topdir)/zephyr")"
cd -P "$ET"
```

The physical paths let west find the workspace and give CMake consistent paths
when the module is a symlink.

The manual examples use named build directories and `west build -p always` to
regenerate the selected firmware build. Keep your bundles and captures outside
the build directory. If West cannot clean an incomplete build, move the build
directory to an unused backup name, such as `mv "$BUILD" "$BUILD.previous"`,
and rerun the build command.

For an external checkout, set `ET` to its absolute path instead and add
`-DZEPHYR_EXTRA_MODULES="$ET"` to the CMake arguments of `west build`.

| Target | Board name for helpers | Model target |
|---|---|---|
| Corstone-300 FVP | `mps3/corstone300/fvp` | `ethos-u55-128` |
| Corstone-320 FVP | `mps4/corstone320/fvp` | `ethos-u85-256` |
| Ensemble E8 DevKit (DK-E8) | `ensemble_e8_dk` | `ethos-u55-256` or `ethos-u85-256` |

FVP runs without a board. For the Ensemble E8 DevKit, see the
[Alif Ensemble E8 workspace instructions](../../README.md#alif-ensemble-e8-workspace).

## Export a bundle

```sh
MODEL_DIR="$ET/out/zephyr/models"
mkdir -p "$MODEL_DIR" &&
python -m executorch.backends.arm.scripts.aot_arm_compiler \
  --model_name ds_cnn --quantize --delegate --bundleio \
  --target ethos-u85-256 --memory_mode Shared_Sram \
  --output "$MODEL_DIR/ds-cnn-u85.bpte"
```

This uses the same [Arm AoT compiler](../../../examples/arm/README.md) as the
MobileNetV2 sample. It quantizes and lowers the model, then packages the program
with inputs and quantized PyTorch reference outputs. Export for the NPU and MAC
count in the table above. `Shared_Sram` matches this sample's firmware.

## Model loading modes

Each mode accepts `.bpte` and plain `.pte`. Plain `.pte` supports methods
whose inputs are tensors or `None`. Use `.bpte` to supply explicit input values.

| Target | Embedded in ELF | Loaded separately |
|---|---|---|
| FVP | Default; set `ET_PTE_FILE_PATH` | Use `preloaded.conf` and FVP `--data` |
| Ensemble E8 DevKit | Use `embedded.conf` and `ET_PTE_FILE_PATH` | Default; transfer through J-Link |

**Embedded:** changing the model requires rebuilding, and reflashing on hardware.
**Separate:** reuse the firmware and transfer only the new model and test data.
The firmware must still support its operators, NPU configuration, and memory
requirements. Reload separately staged models after a reset or power cycle.

### FVP: model embedded in ELF

For Corstone-320, source the Arm tools environment before configuring:

```sh
source "$ET/examples/arm/arm-scratch/setup_path.sh"
BUILD="$ET/out/zephyr/manual/corstone320-embedded"
ARMFVP_EXTRA_FLAGS="-C mps4_board.subsystem.ethosu.num_macs=256" \
  west build -p always -d "$BUILD" -b mps4/corstone320/fvp \
  "$ET/zephyr/samples/bundleio" -- \
  -DET_PTE_FILE_PATH="$MODEL_DIR/ds-cnn-u85.bpte" &&
west build -d "$BUILD" -t run
```

Expected output:

```text
BundleIO verification PASS
Model run PASS: error=0x0 outputs=1 bytes=48
```

Press Ctrl+C after the result. The firmware idles after execution. To bound the
run, add `--simlimit 10` to `ARMFVP_EXTRA_FLAGS` before configuring the build.
Zephyr captures FVP options during CMake configuration; use `west build -c`
after changing them.

For Corstone-300, export `ethos-u55-128`, build for `mps3/corstone300/fvp` in a
separate build directory, and set `ARMFVP_EXTRA_FLAGS="-C ethosu.num_macs=128"`.

### FVP: model loaded separately

Build the firmware without a model, then load the BPTE into its reserved DDR:

```sh
BUILD="$ET/out/zephyr/manual/corstone320-preloaded"
west build -p always -d "$BUILD" -b mps4/corstone320/fvp \
  "$ET/zephyr/samples/bundleio" -- \
  -DEXTRA_CONF_FILE=preloaded.conf &&
west build -d "$BUILD" -t run -- \
  "-DARMFVP_EXTRA_FLAGS=-C;mps4_board.subsystem.ethosu.num_macs=256;--data;$MODEL_DIR/ds-cnn-u85.bpte@0x71000000"
```

Expect the same PASS messages. To test another bundle, stop FVP and repeat the
run command with a new file after `--data`. The firmware ELF stays the same.
For a direct FVP launch, use `--data /path/model.bpte@0x71000000` with the
normal board options and `-a "$BUILD/zephyr/zephyr.elf"`.
The model must fit the 16 MiB staging region.

### Corstone-320 smoke test

These CI commands use the checked-in test bundle. Run them from the west
workspace with the ExecuTorch development environment active.

<!-- RUN setup_corstone320 -->
```sh
ET="${ET:-$(realpath "$(west list executorch -f '{abspath}')")}"
source "$ET/examples/arm/arm-scratch/setup_path.sh"
```

<!-- RUN test_ethos-u85_smoke -->
```sh
SMOKE_DIR="$ET/out/zephyr/smoke/corstone320"
SMOKE_MODEL="$ET/extension/module/test/resources/bundled_program.bpte"
CAPTURE="$SMOKE_DIR/capture-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$SMOKE_DIR"
ARMFVP_EXTRA_FLAGS="-C mps4_board.subsystem.ethosu.num_macs=256 --simlimit 10" west build -p always -d "$SMOKE_DIR/embedded" -b mps4/corstone320/fvp "$ET/zephyr/samples/bundleio" -t run -- -DET_PTE_FILE_PATH="$SMOKE_MODEL" -DZEPHYR_EXTRA_MODULES="$ET" | tee "$SMOKE_DIR/embedded.log"
grep -q 'BundleIO verification PASS' "$SMOKE_DIR/embedded.log"
grep -q 'Model run PASS' "$SMOKE_DIR/embedded.log"
python "$ET/zephyr/samples/bundleio/run.py" --board mps4/corstone320/fvp --target ethos-u85-256 --build-root "$SMOKE_DIR/builds" --model "$SMOKE_MODEL" --etdump --output "$CAPTURE"
test -s "$CAPTURE/run.etdump"
python -m pytest -q "$ET/zephyr/samples/bundleio/tests"
```

### Board preparation

Use the upstream `ensemble_e8_dk` board port in the same Zephyr workspace
as the FVP targets. Select the HP core for either U55 or U85.

The run helper accepts `ensemble_e8_dk`. For the manual `west` commands
below, select the full target once:

```sh
BOARD=ensemble_e8_dk/ae822fa0e5597ls0/rtss_hp
```

Install SEGGER J-Link and put `JLinkExe` on PATH. Connect power and debug USB.
A new board may first need Secure Enclave provisioning. Follow the
[Zephyr board instructions](https://docs.zephyrproject.org/latest/boards/alif/ensemble_e8_dk/doc/index.html).
For a manual flash, run `west flash -d <build-dir> -r jlink` with the same
build directory you used for `west build`. Use the board instructions for
boot configuration.

### Ensemble E8 DevKit: model loaded separately

Export a U55 bundle, then build and flash the runtime once. Each capture gets
its own directory under the named run directory:

```sh
RUN_DIR="$ET/out/zephyr/manual/ds-cnn-u55"
BUILD="$RUN_DIR/build"
CAPTURE="$RUN_DIR/capture-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR" &&
python -m executorch.backends.arm.scripts.aot_arm_compiler \
  --model_name ds_cnn --quantize --delegate --bundleio \
  --target ethos-u55-256 --memory_mode Shared_Sram \
  --output "$RUN_DIR/ds-cnn-u55.bpte" &&
west build -p always -d "$BUILD" -b "$BOARD" "$ET/zephyr/samples/bundleio" &&
west flash -d "$BUILD" -r jlink --no-rebuild &&
python "$ET/zephyr/samples/bundleio/run.py" \
  --build-dir "$BUILD" --model "$RUN_DIR/ds-cnn-u55.bpte" \
  --device AE822FA0E5597LS0_M55_HP --output "$CAPTURE"
```

The helper restarts the flashed application, transfers the model to RAM, and
captures outputs through J-Link. UART is optional. Expect `"success": true`
and `"verified": true` in `$CAPTURE/result.json`.

For the next model, keep `$BUILD` and repeat only the export and `run.py`
commands with a new bundle filename and capture directory. With
`--build-dir`, add `--jlink /path/JLinkExe` if needed.

For U85, export `ethos-u85-256` and build a separate runtime:

```sh
BUILD="$ET/out/zephyr/manual/bundle-u85"
west build -p always -d "$BUILD" -b "$BOARD" "$ET/zephyr/samples/bundleio" -- \
  -DEXTRA_CONF_FILE=u85.conf -DEXTRA_DTC_OVERLAY_FILE=u85.overlay &&
west flash -d "$BUILD" -r jlink --no-rebuild
```

Pass that build directory and the U85 bundle to `run.py`. U55 and U85 share the
M55 HP core and probe: flash matching firmware when switching NPU variants.

### Ensemble E8 DevKit: model embedded in ELF

```sh
RUN_DIR="$ET/out/zephyr/manual/ds-cnn-u55-embedded"
BUILD="$RUN_DIR/build"
mkdir -p "$RUN_DIR" &&
python -m executorch.backends.arm.scripts.aot_arm_compiler \
  --model_name ds_cnn --quantize --delegate --bundleio \
  --target ethos-u55-256 --memory_mode Shared_Sram \
  --output "$RUN_DIR/ds-cnn-u55.bpte" &&
west build -p always -d "$BUILD" -b "$BOARD" "$ET/zephyr/samples/bundleio" -- \
  -DEXTRA_CONF_FILE=embedded.conf -DET_PTE_FILE_PATH="$RUN_DIR/ds-cnn-u55.bpte" &&
west flash -d "$BUILD" -r jlink --no-rebuild &&
python -m serial.tools.miniterm /dev/ttyACM0 115200
```

Select `SW4=U4` for the HP console and reset the board with the terminal open.
Expect the same PASS messages as FVP. Exit miniterm with Ctrl+]. Embedded runs
use UART rather than the J-Link transfer helper. The model survives power
cycles; changing it requires rebuilding and reflashing.

For U85, use `-DEXTRA_CONF_FILE="u85.conf;embedded.conf"`,
`-DEXTRA_DTC_OVERLAY_FILE=u85.overlay`, and a matching bundle.

## Optional build/run helper

Give the exported bundle to the helper to build the firmware, flash hardware
targets, and transfer the model in one command:

```sh
python zephyr/samples/bundleio/run.py \
  --board mps4/corstone320/fvp --target ethos-u85-256 \
  --model "$MODEL_DIR/ds-cnn-u85.bpte" \
  --output "$ET/out/zephyr/captures/fvp-ds-cnn-$(date +%Y%m%d-%H%M%S)"
```

For the Ensemble E8 DevKit, use `--board ensemble_e8_dk` with `--target ethos-u55-256` or
`--target ethos-u85-256` and a matching bundle.

Choose another board/target pair from the setup table. Builds are cached under
`out/zephyr/builds/bundleio/BOARD/TARGET`, with `/` in board names replaced by `_`.
Short names resolve to the full target and reuse the same cached builds.
Each command builds incrementally and invokes hardware flashing once. J-Link
skips flash banks whose contents already match. Use `--build-dir` to reuse
already-flashed firmware without that initial check. Flash again after a
rebuild so the ELF's debugger symbols match the firmware on the board. Run
one session per probe. Board profiles live in [boards.yaml](boards.yaml).

For `--board` hardware runs, use `export JLINK_EXE=/path/to/JLinkExe` to
select the executable for both flashing and model transfer.

Useful options: `--testset N` selects a bundled case, `--no-verify` captures
without reference comparison, `--timeout 120` allows longer transfers, and
`--dry-run` with `--build-dir` checks the file and ELF without board access.
The helper exits
nonzero on failure. It has no pytest dependency.

## Using another model

Use `--model_name` to select another registered example or a Python file
containing an evaluated `ModelUnderTest` instance and a `ModelInputs` tuple:

```python
import torch

class MyModel(torch.nn.Module):
    def forward(self, x):
        return x + x

ModelUnderTest = MyModel().eval()
ModelInputs = (torch.ones(1, 4),)
```

Pass `--model_name /path/my_model.py` in the export command. Load trained weights
in that file. Use `--model_input /path/inputs.pt` to supply a tensor or tuple saved
with `torch.save`, and `--calibration_data` for representative prepared inputs.
Inputs must match the model's preprocessing. See the compiler's `--help` for
supported model formats and calibration options.

To export a plain program, omit `--bundleio` and use an output ending in `.pte`.
Plain PTE runs use generated tensor inputs filled with ones and cannot verify
outputs. BPTE supplies test inputs and supports reference verification. When
creating bundles through the [BundleIO API](https://docs.pytorch.org/executorch/stable/bundled-io.html),
reference outputs are optional. Pass `--no-verify` to the host helper for
bundles without references. For manual embedded and preloaded runs, build
with `CONFIG_SAMPLE_BUNDLE_VERIFY=n`.

## Inspect, compare, and profile

BundleIO compares captured outputs with bundled references. The example uses
quantized PyTorch references; comparison with float models or labeled datasets
is a separate accuracy check. See
[`compare_results`](../../../docs/source/model-debugging.md) for SNR, MSE, and
cosine-similarity analysis.

### Optional visualization tools

Install [Model Explorer and its adapters](../../../examples/arm/README.md#setupsh)
if missing, using the same Python version as your active environment:

```sh
./examples/arm/setup.sh --i-agree-to-the-contained-eula --enable-model-explorer
export PYTHONPATH="$ET/examples/arm/arm-scratch/model-explorer:${PYTHONPATH:-}"
```

### Inspect the program in Model Explorer

Extract the exact compiled program from the tested BPTE:

```sh
python - "$MODEL_DIR/ds-cnn-u85.bpte" <<'PYTHON'
import sys
from pathlib import Path
from executorch.devtools.bundled_program.serialize import (
    deserialize_from_flatbuffer_to_bundled_program,
)

bundle = deserialize_from_flatbuffer_to_bundled_program(
    Path(sys.argv[1]).read_bytes()
)
out = Path("out/zephyr/model-explorer")
out.mkdir(parents=True, exist_ok=True)
(out / "model.pte").write_bytes(bytes(bundle.program))
PYTHON
python examples/arm/visualize.py --model_dir out/zephyr/model-explorer --pte
```

The PTE graph shows operators, tensor shapes, and delegate boundaries. Viewing
the TOSA graph inside a compiled delegate also needs its matching export artifacts.

### Profiling

Export an ETRecord with the bundle, then run that bundle with `--etdump`.
The ETRecord contains the graph and the ETDump contains the runtime timings.

```sh
PROFILE_DIR="$ET/out/zephyr/profiles/ds-cnn-$(date +%Y%m%d-%H%M%S)"
python -m executorch.backends.arm.scripts.aot_arm_compiler \
  --model_name ds_cnn --quantize --delegate --bundleio --etrecord \
  --target ethos-u55-128 --memory_mode Shared_Sram \
  --output "$PROFILE_DIR/ds-cnn.bpte" &&
mv "$PROFILE_DIR/ds-cnn_etrecord.bin" "$PROFILE_DIR/ds-cnn.etrecord" &&
python zephyr/samples/bundleio/run.py --board mps3/corstone300/fvp \
  --target ethos-u55-128 --model "$PROFILE_DIR/ds-cnn.bpte" \
  --etdump --output "$PROFILE_DIR/capture"
```

For other boards, use the matching board and export target from the setup table.
The helper publishes `capture/run.etdump` for both J-Link and FVP runs.
For a manual J-Link build, set `CONFIG_SAMPLE_BUNDLE_ETDUMP=y`, then capture
with `run.py --build-dir`. For an FVP trace, use the semihosted helper above.
Profiling reserves a 256 KiB trace buffer by default. On boards that reuse
the model region, this comes from the arena after the model. Use the same
profiling settings for performance comparisons.
The Zephyr runtime records timestamps in nanoseconds.

Use [Inspector](../../../docs/source/runtime-profiling.md) to print timing events
and save them to a TSV file:

```sh
python -m executorch.devtools.inspector.inspector_cli \
  --etrecord_path "$PROFILE_DIR/ds-cnn.etrecord" \
  --etdump_path "$PROFILE_DIR/capture/run.etdump" \
  --source_time_scale ns --target_time_scale ms \
  --tsv_path "$PROFILE_DIR/timings.tsv"
```

To see timings on the graph, install and start the
[ExecuTorch extension for Model Explorer](https://pypi.org/project/executorch-extension-model-explorer/):

```sh
python -m pip install executorch-extension-model-explorer
model-explorer --extensions=executorch_extension_model_explorer
```

Open `ds-cnn.etrecord`, then choose **Add per-node data → ETDump Profiling
Overlay** and select `capture/run.etdump`. The overlay shows timings for events
that can be mapped to graph nodes. Inspector shows the full timing table.

For FVP operator-level PMU traces, see the Arm example's
[measured-cycle overlays](../../../examples/arm/model-explorer.md#overlay-measured-ethos-u-cycles).

## Memory and limits

The runtime must support the model's operators and dtypes. Board configurations
and memory regions are in `boards/*.conf` and `boards/*.overlay`.

| Target | Model | Method arena | NPU scratch | Output capture |
|---|---|---|---|---|
| Corstone-300 FVP | 16 MiB DDR | 16 MiB DDR | 2 MiB ISRAM | 8 MiB DDR |
| Corstone-320 FVP | 16 MiB DDR | 16 MiB DDR | 4 MiB ISRAM | 8 MiB DDR |
| Ensemble E8 DevKit | Shares 6 MiB SRAM with arena | Space after model | 2 MiB SRAM | Reuses scratch after execution |

E8 uses `0x03000000` for the model/arena, `0x03600000` for scratch/capture,
and 1 MiB of separate DTCM at `0x20000000` for Zephyr data, heap, and stacks.
These allocations fit its 8 MiB striped SRAM; SRAM aliases add no capacity.
Embedded E8 models must also fit remaining MRAM. Increasing a configured
buffer size does not increase physical memory.

BPTE inputs can share bundle storage when exported with
`MemoryPlanningPass(alloc_graph_input=False)`. Keep the bundle alive throughout
execution, in memory accessible to the backend with its required alignment.
Planned inputs instead use a separate buffer and copy; plain PTE exports retain
this behavior.
Plain PTE inputs are filled with ones in the method arena, so their buffers
must fit alongside the model's planned memory rather than in Zephyr's heap.

`CONFIG_SAMPLE_BUNDLE_REUSE_MEMORY` places the arena after the model and reuses
scratch for capture. Without it, `CONFIG_SAMPLE_BUNDLE_ARENA_SIZE` sets a separate
arena. `CONFIG_SAMPLE_BUNDLE_OUTPUT_SIZE` limits captured outputs. After changing
overlays, use `west build -p always` and repeat your CMake arguments.

Captures contain `result.json`, `output-N.bin`, and transport logs. Tensor bytes
retain their physical dimension order, recorded as `dim_order`. On FVP,
`result.json` can also include the simulator diagnostic for a failed run.
The debugger captures up to 16 tensor outputs of rank at most 8.
Only load trusted programs. New boards need suitable memory configuration and
a supported transport; the current helper targets little-endian Cortex-M.
