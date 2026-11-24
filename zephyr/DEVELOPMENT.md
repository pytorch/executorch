# Zephyr workspace setup for ExecuTorch development

This optional helper supports development and testing from an existing
ExecuTorch checkout. It uses standard Zephyr tools and reuses an existing
workspace when available. It is not required to use ExecuTorch as a Zephyr
module. For a configured Zephyr workspace, start with the
[normal west workflow](README.md#add-executorch-to-the-workspace).

This walkthrough was tested on Linux x86_64 with Python 3.12. Other host
setups can work when supported by Zephyr and the selected target tools.
Use a working ExecuTorch Python environment, Git, and the usual
[Zephyr host dependencies](https://docs.zephyrproject.org/latest/develop/getting_started/index.html).
Run the commands below from the ExecuTorch checkout you want to test. The
helper reuses that checkout, including local edits, without cloning or
reinstalling ExecuTorch. Define its path for the shell snippets:

```sh
export ET="$PWD"
```

## Prepare once

Start with an FVP simulator: it runs on your host without a development board
or debug probe. Activate your ExecuTorch Python environment and choose a target:

```sh
# Corstone-300 FVP (Ethos-U55)
python zephyr/setup_workspace.py --board mps3/corstone300/fvp

# Corstone-320 FVP (Ethos-U85)
python zephyr/setup_workspace.py --board mps4/corstone320/fvp
```

Both targets work with the existing [hello-executorch](samples/hello-executorch/README.md)
and [mv2-ethosu](samples/mv2-ethosu/README.md) samples, as well as the BundleIO
runner.
Install the FVP executable separately as described below.

For physical hardware, follow the sample's
[board preparation](samples/bundleio/README.md#board-preparation).
For example, select the Ensemble E8 DevKit with:

```sh
python zephyr/setup_workspace.py --board ensemble_e8_dk
```

The sample helper and pytest resolve `ensemble_e8_dk` to
`ensemble_e8_dk/ae822fa0e5597ls0/rtss_hp` and show the full target when running.
Ambiguous short names require a full target. Raw `west build` commands use
Zephyr's full board targets.
Additional hardware ports can reuse these interfaces with appropriate Zephyr
board configuration and a supported transport.

Setup prepares host dependencies. The sample or pytest builds and runs the
firmware on FVP, or builds and flashes it for a physical board.

The helper reuses an existing selected workspace, a containing west workspace,
or one recorded by an earlier BundleIO build. Otherwise it creates
`out/zephyr/workspaces/upstream`, shared by FVP and hardware.

[workspaces.json](workspaces.json) defines the upstream Zephyr revision,
SDK version, and toolchain for new developer workspaces. The Zephyr CI script
also reads the SDK version there to select its download cache. The helper
keeps existing workspaces at their current revisions and reuses a compatible
SDK. Zephyr checks board and SDK compatibility during the build.

For a new workspace, the helper delegates module and Python dependency setup
to `west` and installs a missing SDK through `west sdk install`. The helper
uses the current ExecuTorch checkout directly. Use the standard setup for
ExecuTorch and its submodules, Vela, FVP, and SEGGER J-Link.

Generated workspaces, tools, settings, and firmware builds live under
`out/zephyr/`, which is ignored by Git. A successful selection is remembered
per profile. No shell exports are needed for the BundleIO helper or pytest.

## Choose an explicit workspace location

For scripts or CI, select a workspace explicitly. From the ExecuTorch checkout:

```sh
export ET_WORKSPACE="${ET}/out/zephyr/workspaces/upstream"
```

<!-- RUN setup_workspace -->
```bash
python "${ET}/zephyr/setup_workspace.py" --profile upstream --workspace "${ET_WORKSPACE}"
```

For manual west commands, load the resolved paths:

```sh
eval "$(python "${ET}/zephyr/setup_workspace.py" --profile upstream --workspace "${ET_WORKSPACE}" --check --shell)"
```

## Use an existing workspace

Select it once, even if this ExecuTorch checkout is outside that workspace:

```sh
python zephyr/setup_workspace.py --board mps4/corstone320/fvp --workspace /path/to/zephyr-workspace
```

The helper is optional in an already configured Zephyr workspace: you can use
the sample's standard `west build` commands directly. Set `ET` to this checkout
and add it to the extra Zephyr modules for this shell.

<!-- RUN use_checkout -->
```sh
export ZEPHYR_EXTRA_MODULES="${ZEPHYR_EXTRA_MODULES:+${ZEPHYR_EXTRA_MODULES};}${ET}"
```

The default sample commands use the module registered in the west workspace.

Running `setup_workspace.py` there detects and reuses the workspace, finds the
SDK and optional J-Link executable, and remembers their locations. Keep using
Zephyr's normal commands for repository and Python dependency setup. Use
`--check` for detection without installing a missing SDK.

An ExecuTorch checkout already inside a west workspace uses that workspace
unless explicitly overridden. `ZEPHYR_BASE` remains an explicit override too.
All supported targets use the upstream profile. You can reuse the same Zephyr
workspace for FVP and hardware if it supports the targets you want to run.

To check installed dependencies without downloading anything:

```sh
python zephyr/setup_workspace.py --board mps4/corstone320/fvp --check
```

For manual `west` commands, resolve the same setup into the current shell:

```sh
eval "$(python zephyr/setup_workspace.py --board mps4/corstone320/fvp --check --shell)"
```

This supplies `ET`, `ET_WORKSPACE`, tool paths, `ZEPHYR_BASE`, and
`ZEPHYR_EXTRA_MODULES`, adding this checkout alongside any existing extra modules.
The BundleIO helper resolves these internally. Explicit `ZEPHYR_SDK_INSTALL_DIR` and
`JLINK_EXE` settings are respected. Registered SDKs and compatible tools from
previous builds are reused. Ambiguous workspace discovery requires an explicit
`--workspace`; the helper does not search the whole home directory.

## Model export and simulation tools

Follow [Model export](README.md#model-export) to install ExecuTorch, Vela, and
FVP as needed. Use the same Python environment for export and testing.

For optional graph inspection tools, follow the sample's
[visualization setup](samples/bundleio/README.md#optional-visualization-tools).

Continue with the [BundleIO sample walkthrough](samples/bundleio/README.md), or
[run existing pytest cases](../backends/test/ZEPHYR.md).
