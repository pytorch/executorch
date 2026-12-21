# ExecuTorch deployment on Arm Cortex-M with Keil Studio

This guide describes how to deploy ExecuTorch models on Arm&reg; Cortex&reg;-M using Keil Studio and CMSIS-Toolbox MLOps.

- **Target-aware deployment** — [CMSIS-Toolbox MLOps](https://open-cmsis-pack.github.io/cmsis-toolbox/build-overview/#mlops-integration) passes the CPU and NPU settings for your selected device or board to the tools that prepare your model for the firmware build.
- **Reproducible real-world data** — The [SDS Framework](https://www.keil.arm.com/packs/sds-arm/overview/) lets you record sensor data once and replay it on a simulator and a physical board to compare inference results.
- **AI-assisted development** — The [CMSIS Developer Assistant](https://marketplace.visualstudio.com/items?itemName=Arm.cmsis-developer-assistant) connects your coding agent to the project, build tools and debugger in [Keil Studio for VS Code](https://marketplace.visualstudio.com/items?itemName=Arm.keil-studio-pack). You can ask the agent to investigate a build error or inspect a prediction on the device.

The Arm article [Making Edge AI Development More Productive](https://developer.arm.com/community/arm-community-blogs/b/tools-software-ides-blog/posts/making-edge-ai-development-more-productive) shows how these capabilities work together.

## From a PyTorch model to a Cortex-M application

**Start with the [ExecuTorch template](https://github.com/Arm-Examples/ExecuTorch-template#choose-a-template).** Choose a CMSIS or Zephyr project for your hardware, either a Cortex-M CPU alone or a Cortex-M CPU with an Ethos-U NPU.

Each project includes the TinyCNN example so you can verify the setup before introducing your own model. The template's tools use the model and target configuration to generate an **AI layer** containing the model program and the build settings for your application.

<p align="center">
  <img src="_static/img/cortex-m-deployment.svg" alt="AI layer generation for CMSIS and Zephyr applications on Cortex-M" />
</p>

To adapt the project to your hardware, select a [device](https://www.keil.arm.com/devices/) for a custom design or a [board](https://www.keil.arm.com/boards/) for a development kit from the Arm Keil catalog.

CMSIS-Toolbox resolves the selected target and writes the model and processor settings to `*.cbuild-mlops.yml`. The [ExecuTorch template's AI layer generator](https://github.com/Arm-Examples/ExecuTorch-template#create-the-ai-layer) reads this file and prepares one or more programs for the firmware. For a prebuilt `.pte`, the generator checks compatibility and packages the program unchanged.

## What do you need to get started?

Keil Studio and the ExecuTorch template manage most of the software dependencies for deployment. If you work with an AI coding agent, add the CMSIS Developer Assistant.

| Resource | What it provides |
| --- | --- |
| [Keil Studio for VS Code](https://marketplace.visualstudio.com/items?itemName=Arm.keil-studio-pack) | An integrated development environment with CMSIS-Toolbox, toolchain management, build, simulation and debugging support. |
| [CMSIS Developer Assistant](https://marketplace.visualstudio.com/items?itemName=Arm.cmsis-developer-assistant) | Connects your AI coding agent to the development environment, project configuration and target hardware. |
| [ExecuTorch template](https://github.com/Arm-Examples/ExecuTorch-template) | Ready-to-use CMSIS and Zephyr projects, Python environment setup, model conversion, AI layer generation and example applications. |

Follow the [template prerequisites](https://github.com/Arm-Examples/ExecuTorch-template#prerequisites) to set up your development environment.

### Software components

The project configuration and generated AI layer determine which components your application needs.

| Component | Purpose |
| --- | --- |
| [PyTorch::ExecuTorch](https://www.keil.arm.com/packs/executorch-pytorch/overview/) | ExecuTorch runtime, CPU operators and Ethos-U backend. |
| [ARM::CMSIS-Ethos-U](https://www.keil.arm.com/packs/cmsis-ethos-u-arm/overview/) | Ethos-U driver interfaces and hardware integration for CMSIS applications. |
| [SDS Framework](https://www.keil.arm.com/packs/sds-arm/overview/) | Recording and playback of real-world data for repeatable testing. |
| [Device Family Packs and Board Support Packs](https://www.keil.arm.com/packs/) | Target-specific processor settings, memory configuration and hardware support. |

The Zephyr projects in the ExecuTorch template repository use the [PyTorch::ExecuTorch](https://www.keil.arm.com/packs/executorch-pytorch/overview/) pack as an external Zephyr module and rely on Zephyr's native board support and Ethos-U driver integration.

## How the AI layer fits into your application

In a **CMSIS project**, the generated software layer (`*.clayer.yml`) lists the model sources and selects components from the software packs. In a **Zephyr application**, the generated `CMakeLists.txt` adds the model sources, while `components.conf` and `operators.conf` enable the runtime, backends and CPU operators provided by the `PyTorch::ExecuTorch` pack through Kconfig.

In both cases, the application prepares input tensors, invokes inference and interprets the results. Moving from CPU-only inference to Ethos-U can leave this application code unchanged if the model inputs and outputs stay the same. The program must match the new NPU configuration, and the firmware still needs CPU operators for any operations that were not delegated.

For details on model export and supported operators, see the [Cortex-M backend](backends/arm-cortex-m/arm-cortex-m-overview.md) for CPU acceleration and the [Ethos-U backend](backends/arm-ethos-u/arm-ethos-u-overview.md) for NPU acceleration.

## Test inference with repeatable inputs

The [Synchronous Data Stream (SDS) Framework](https://www.keil.arm.com/packs/sds-arm/overview/) records and replays data streams for testing. For example, replay the same camera frames on a Fixed Virtual Platform (FVP) and a physical board, record the predictions from each run and compare them with reference results using a defined tolerance. Reusing the recording lets you check for regressions after changing the model, firmware or target.

SDS is part of the test setup. The deployed application can use live sensor inputs without SDS. See [Create repeatable tests with SDS](https://github.com/Arm-Examples/.github/blob/main/profile/executorch.md#create-repeatable-tests-with-sds) for the setup and examples.

## Examples and further reading

**Agentic AI development** lets you guide a coding agent through implementation and testing. In the [ExecuTorch Face Recognition example](https://github.com/Arm-Examples/ExecuTorch-Face-Recognition), an agent used the CMSIS Developer Assistant (CDA) to implement and test face recognition on the Corstone-320 simulator, port the application to the Alif AppKit-E8 and add SDS recording and playback for repeatable tests. The project includes the [prompts used at each stage](https://github.com/Arm-Examples/ExecuTorch-Face-Recognition#creating-the-application-with-cda-prompts).

The [ExecuTorch on Real Devices](https://github.com/Arm-Examples/#executorch-on-real-devices) collection shows how developers use coding agents to integrate models into applications, validate them on hardware and test them with recorded sensor data.

## Other Cortex-M deployment workflows

The following tutorials use their own export and build steps. Neither uses CMSIS-Toolbox MLOps to generate the AI layer described on this page.

- [Raspberry Pi Pico 2](pico2_tutorial.md) exports an MNIST classifier and builds the Pico 2 firmware. The INT8 variant uses CMSIS-NN to accelerate inference on the CPU.
- [Zephyr on Corstone and Alif E8](zephyr_alif_tutorial.md) exports MobileNetV2 for Ethos-U and builds the Zephyr application directly with `west`.
