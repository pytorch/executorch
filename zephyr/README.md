# Executorch

**ExecuTorch** is PyTorch's unified solution for deploying AI models on-device—from smartphones to microcontrollers—built for privacy, performance, and portability. It powers Meta's on-device AI across **Instagram, WhatsApp, Quest 3, Ray-Ban Meta Smart Glasses**, and [more](https://docs.pytorch.org/executorch/main/success-stories.html).

This folder adds ExecuTorch so it can be build and run in the Zephyr project as a external module. This includes an example under zephyr/samples/hello-executorch of running executor runners with Arm&reg; Ethos&trade;-U backend on a Corstone&trade; FVP, targeting the Zephyr RTOS.

# Requirements

Setup a venv (or conda)
```
mkdir <zephyr_build_root>
cd <zephyr_build_root>
python3 -m venv .zephyr_venv
source .zephyr_venv/bin/activate
```

Install requirements
<!-- RUN install_reqs -->
```
pip install west "cmake>=3.28,<4.0.0" pyelftools ninja jsonschema
```

Setup zephyr repo
<!-- RUN west_init -->
```
west init --manifest-rev v4.5.0
```

# Usage with Zephyr

To pull in ExecuTorch as a Zephyr module, either add it as a West project in the west.yaml file or pull it in by adding a submanifest (e.g. zephyr/submanifests/executorch.yaml)

# Create executorch.yaml under zephyr/submanifests

There is an example executorch.yaml in this folder you can copy or just create a new file <zephyr_build_root>/zephyr/submanifests/executorch.yaml with the following content:

<zephyr_build_root>/zephyr/submanifests/executorch.yaml
```
manifest:
  projects:
    - name: executorch
      url: https://github.com/pytorch/executorch
      revision: main
      path: modules/lib/executorch
```

## Run west config and update:

Add ExecuTorch and Ethos-U driver to Zephyr
<!-- RUN west_config -->
```
west config manifest.project-filter -- -.*,+zephyr,+executorch,+cmsis,+cmsis_6,+cmsis-nn,+hal_ethos_u
west update
```

## Install Zephyr Python packages

<!-- RUN west_packages_install -->
```
west packages pip --install
```

## Install Zephyr SDK

<!-- RUN west_sdk_install -->
```
west sdk install --gnu-toolchains arm-zephyr-eabi
```

Or install Zephyr SDK according to Zephyr's guides for other targets.

## Setup and install ExecuTorch

Setup ExecuTorch
<!-- RUN install_executorch -->
```
cd modules/lib/executorch/
git submodule sync
git submodule update --init --recursive
./install_executorch.sh
cd ../../..
```

## Prepare Ethos-U tools like Vela compiler and Corstone 300/320 FVP

This is needed to convert python models to PTE files for Ethos-Ux5 and also installs Corstone 300/320 FVP so you can run and test.

Make sure to read and agree to the Corstone eula

Install TOSA, vela and FVPs
<!-- RUN install_arm_tools -->
```
modules/lib/executorch/examples/arm/setup.sh --i-agree-to-the-contained-eula
. modules/lib/executorch/examples/arm/arm-scratch/setup_path.sh
```

## Model export

Use an ExecuTorch Python environment with the selected backend's export tools.
See the [source installation guide](../docs/source/using-executorch-building-from-source.md)
and [Arm setup](../examples/arm/README.md) for ExecuTorch, Vela, and FVP.

## Alif Ensemble E8 workspace

The `ensemble_e8_dk` board uses upstream Zephyr
4.4.0, so it can share the workspace used for FVP. See the
[BundleIO board instructions](samples/bundleio/README.md#board-preparation)
for probe, boot configuration, and UART setup.

## Troubleshooting

### Missing or incompatible flatc

BundleIO generates C++ schema headers during the build. This needs a **host**
`flatc` matching `third-party/flatbuffers/include/flatbuffers/base.h`; the other
Zephyr samples do not generate these headers.
Reuse an installed matching compiler, or select it with
`-DFLATC_EXECUTABLE=/absolute/path/flatc`.

If none is available, build it from the submodule:

```sh
cd "$ET"
git submodule update --init third-party/flatbuffers
cmake -S third-party/flatbuffers -B out/zephyr/tools/flatc \
  -DFLATBUFFERS_BUILD_TESTS=OFF -DFLATBUFFERS_BUILD_FLATLIB=OFF
cmake --build out/zephyr/tools/flatc --target flatc --parallel 2
export PATH="$ET/out/zephyr/tools/flatc:$PATH"
```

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
