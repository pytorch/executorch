# ExecuTorch on Zephyr

**ExecuTorch** is PyTorch's unified solution for deploying AI models on-device—from smartphones to microcontrollers—built for privacy, performance, and portability. It powers Meta's on-device AI across **Instagram, WhatsApp, Ray-Ban Meta Smart Glasses, Messenger**, and [more](https://docs.pytorch.org/executorch/main/success-stories.html).

This directory integrates ExecuTorch as a Zephyr module. The
[Hello ExecuTorch sample](samples/hello-executorch/README.md) runs ExecuTorch
with the Arm Ethos-U backend on a simulated Corstone board. The
[BundleIO sample](samples/bundleio/README.md) demonstrates repeatable model
execution and output verification on Corstone-300 and Corstone-320 FVP, and
on hardware such as the Ensemble E8 DevKit (DK-E8).

If you already have an ExecuTorch checkout and need a Zephyr workspace, see
the [development workspace guide](DEVELOPMENT.md).

## Set up a Zephyr workspace

Install the [Zephyr host dependencies](https://docs.zephyrproject.org/latest/develop/getting_started/index.html),
then create a workspace and activate a Python virtual environment.

```sh
mkdir zephyr-workspace
cd zephyr-workspace
python3 -m venv .zephyr_venv
. .zephyr_venv/bin/activate
```

<!-- RUN install_reqs -->
```sh
python -m pip install west 'cmake>=3.28,<4' pyelftools ninja jsonschema
```

Initialize Zephyr.

<!-- RUN west_init -->
```sh
west init --manifest-rev v4.5.0
west config manifest.project-filter -- '-.*,+zephyr,+executorch,+cmsis,+cmsis_6,+cmsis-nn,+hal_ethos_u'
```

Select the projects needed for the Arm samples. If you use this workspace
for other builds, add the listed projects to your existing filter.

## Add ExecuTorch to the workspace

If you already have a checkout, you can [use it as an extra Zephyr
module](DEVELOPMENT.md#use-an-existing-workspace). CI uses this option to
build the revision under test. Skip the submanifest step and keep `ET` set
to your checkout.

Add ExecuTorch as a project in `west.yml` or use the supplied submanifest.
For the submanifest, copy
[`executorch.yaml`](executorch.yaml) into `zephyr/submanifests/`:

<zephyr_build_root>/zephyr/submanifests/executorch.yaml
```yaml
manifest:
  projects:
    - name: executorch
      url: https://github.com/pytorch/executorch
      revision: main
      path: modules/lib/executorch
```

From the workspace root, update the repositories and install the Zephyr
Python dependencies:

<!-- RUN west_update -->
```sh
west update
west packages pip --install
```

Install the Arm toolchain if the workspace does not already have it:

<!-- RUN west_sdk_install -->
```sh
west sdk install --gnu-toolchains arm-zephyr-eabi
```

For other targets, follow the [Zephyr SDK setup guide](https://docs.zephyrproject.org/latest/develop/getting_started/index.html#install-the-zephyr-sdk).

For a west-managed checkout, set `ET` from the workspace root and initialize
the checkout's submodules before building a sample:

```sh
export ET="$PWD/modules/lib/executorch"
git -C "$ET" submodule update --init --recursive
```

## Model export

If you need to export a model, use an ExecuTorch Python environment with the
selected backend's tools. To install ExecuTorch from source, see the
[source installation guide](../docs/source/using-executorch-building-from-source.md).
With `ET` set to the absolute path to your checkout and the environment active:

<!-- RUN install_executorch -->
```sh
cd "${ET}"
git submodule sync
git submodule update --init --recursive
./install_executorch.sh --editable
```

### Arm Ethos-U export and FVP tools

Install the Arm tools to export Ethos-U models or run the Corstone samples
on FVP. The setup script installs the TOSA tools, Vela, and the Corstone-300
and Corstone-320 FVPs. See the [Arm setup guide](../examples/arm/README.md)
for details and review the license terms before running it.

<!-- RUN install_arm_tools -->
```sh
"${ET}/examples/arm/setup.sh" --i-agree-to-the-contained-eula
. "${ET}/examples/arm/arm-scratch/setup_path.sh"
```

## Alif Ensemble E8 workspace

The Ensemble E8 DevKit uses upstream Zephyr and can share the workspace used
for FVP. See the
[BundleIO board instructions](samples/bundleio/README.md#board-preparation)
for probe, boot configuration, and UART setup.

## Troubleshooting

### Missing or incompatible flatc

Zephyr firmware builds use the host `flatc` built from ExecuTorch's FlatBuffers
submodule. If the sources are missing, run
`git submodule update --init third-party/flatbuffers` in the ExecuTorch checkout.
Use a pristine build if an old cache still points to a different compiler.

# Running sample applications

Build and run instructions for simple Zephyr minimal example setup is documented in
[`zephyr/samples/hello-executorch/README.md`](samples/hello-executorch/README.md).

[BundleIO](samples/bundleio/README.md) runs `.bpte` models with bundled inputs
and reference checks. It supports embedded and separately loaded models on
FVP and the Ensemble E8 DevKit, with optional Model Explorer tools.

## Notable files

# executorch.yaml

Copy this to <zephyr_build_root>/zephyr/submanifests/

# module.yml

Do not remove this file. As mentioned in the official Zephyr [documenation](https://docs.zephyrproject.org/latest/develop/modules.html), for Executorch to be built as Zephyr module, the file `zephyr/module.yml` must exist at the top level directory in the project.

# Reference

<a href="https://docs.pytorch.org/executorch">Documentation</a>

## Related Projects

- [ExecuTorch on Zephyr RTOS with CMSIS](https://github.com/Arm-Examples/cmsis-zephyr-executorch) — An alternative project structure demonstrating ExecuTorch on Zephyr using CMSIS Toolbox for build management.
