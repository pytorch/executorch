# Qualcomm AI Engine Backend

In this tutorial we will walk you through the process of getting started to
build ExecuTorch for Qualcomm AI Engine Direct and running a model on it.

Qualcomm AI Engine Direct is also referred to as QNN in the source and documentation.


<!----This will show a grid card on the page----->
::::{grid} 2
:::{grid-item-card}  What you will learn in this tutorial:
:class-card: card-prerequisites
* In this tutorial you will learn how to lower and deploy a model for Qualcomm AI Engine Direct.
:::
:::{grid-item-card}  Tutorials we recommend you complete before this:
:class-card: card-prerequisites
* [Introduction to ExecuTorch](intro-how-it-works.md)
* [Getting Started](getting-started.md)
* [Building ExecuTorch with CMake](using-executorch-building-from-source.md)
:::
::::


## What's Qualcomm AI Engine Direct?

[Qualcomm AI Engine Direct](https://developer.qualcomm.com/software/qualcomm-ai-engine-direct-sdk)
is designed to provide unified, low-level APIs for AI development.

Developers can interact with various accelerators on Qualcomm SoCs with these set of APIs, including
Kryo CPU, Adreno GPU, and Hexagon processors. More details can be found [here](https://docs.qualcomm.com/doc/80-63442-10/topic/QNN_general_overview.html).

Currently, this ExecuTorch Backend can delegate AI computations to Hexagon processors and Adreno GPU through Qualcomm AI Engine Direct APIs.


## Prerequisites (Hardware and Software)

### Host OS

The QNN Backend is verified on the following host operating systems:

- **Ubuntu 22.04 LTS (x64)**
- **CentOS Stream 9**
- **Windows 10 / 11 (x64)**
- **Windows 10 / 11 (ARM64)** with Qualcomm NPU
- **Windows Subsystem for Linux (WSL)** with Ubuntu 22.04

In general, we verify the backend on the same OS versions that the QNN SDK is officially validated against.  
The exact supported versions are documented in the QNN SDK.

#### Windows (x64 / ARM64) Setup

To build on native Windows platforms, the MSVC toolchain must be installed.
The required MSVC Build Tools can be installed through **Visual Studio Installer**.

For installation instructions, refer to the official [Microsoft Visual Studio Downloads page](https://visualstudio.microsoft.com/downloads/).

#### Windows (WSL) Setup

To install Ubuntu 22.04 on WSL, run the following command in PowerShell or Windows Terminal:

```bash
wsl --install -d ubuntu 22.04
```

This command will install WSL and set up Ubuntu 22.04 as the default Linux distribution.

For more details and troubleshooting, refer to the official Microsoft WSL installation guide: [Install WSL | Microsoft Learn](https://learn.microsoft.com/en-us/windows/wsl/install).

### Hardware:

The QNN backend runs on Qualcomm SoCs (Systems on Chips) across two device families:

- **Android / Linux devices** — connected over `adb`. This example is verified with SM8550 and SM8450.
- **Windows on ARM64 (WoA) devices** — This example is verified with SC8380XP (Qualcomm Snapdragon X Elite).

The target SoC must be one of those listed in the `QcomChipset` enum; see [qc_schema.py](https://github.com/pytorch/executorch/blob/main/backends/qualcomm/serialization/qc_schema.py).

### Software:

[Qualcomm AI Engine Direct SDK](https://developer.qualcomm.com/software/qualcomm-ai-engine-direct-sdk)
 - Click the "Get Software" button to download the latest version of the QNN SDK.
 - Although newer versions are available, we have verified and recommend using QNN 2.51.0 for stability.
 - You can download it directly from the following link: [QNN 2.51.0](https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.51.0.260929/v2.51.0.260929.zip)

The directory with installed Qualcomm AI Engine Direct SDK looks like:
```
|-- GENIE_README.txt
|-- LICENSE.pdf
|-- NOTICE.txt
|-- NOTICE_WINDOWS.txt
|-- QAIRT_ReleaseNotes.txt
|-- QNN_NOTICE.txt
|-- QNN_README.txt
|-- QNN_TFLITE_DELEGATE_NOTICE.txt
|-- QNN_TFLITE_DELEGATE_README.txt
|-- QNN_TFLITE_DELEGATE_ReleaseNotes.txt
|-- benchmarks
|-- bin
|-- docs
|-- examples
|-- include
|-- lib
|-- lib-safe
|-- sdk.yaml
`-- share
```

On Android / Linux devices:

 - Follow ExecuTorch recommended Python version.
 - A compiler to compile AOT parts, e.g., the GCC compiler comes with Ubuntu LTS. g++ version need to be 13 or higher.
 - [Android NDK](https://developer.android.com/ndk). This example is verified with NDK 26c.
 - (Optional) Target toolchain for linux embedded platform.

On Windows on ARM64 (WoA) devices:

 - Install the **AMD64 version of Python** to run AOT compilation under x64 emulation. This is required because certain Python modules used in the AOT workflow do not currently provide ARM64 prebuilt wheels.
 - MSVC Build Tools.


## Setting up your developer environment

### Conventions

`$QNN_SDK_ROOT` refers to the root of Qualcomm AI Engine Direct SDK,
i.e., the directory containing `QNN_README.txt`.

`$ANDROID_NDK_ROOT` refers to the root of Android NDK.

`$EXECUTORCH_ROOT` refers to the root of executorch git repository.

### Setup QNN SDK paths and environment variables

For Linux platform:

```bash
source $QNN_SDK_ROOT/bin/envsetup.sh
```

This sets up `LD_LIBRARY_PATH` and other required variables for the QNN SDK tools and libraries.

For Windows platform:

```powershell
& "$env:QNN_SDK_ROOT\bin\envsetup.ps1"
```

### Setup `PYTHONPATH` for ExecuTorch Python APIs

For Linux platform:

```bash
export PYTHONPATH=$EXECUTORCH_ROOT/..:$PYTHONPATH
```

For Windows platform:

```powershell
$env:PYTHONPATH="$env:EXECUTORCH_ROOT\..;$env:PYTHONPATH"
```

## Build

**On Linux platform**, an example script for the below building instructions is [`build.sh`](https://github.com/pytorch/executorch/blob/main/backends/qualcomm/scripts/build.sh).
We recommend to use the script because the ExecuTorch build-command can change from time to time.
The above script is actively used. It is updated more frequently than this tutorial.
An example usage is
```bash
cd $EXECUTORCH_ROOT
# Android target
./backends/qualcomm/scripts/build.sh
# (Optional) Linux embedded target
./backends/qualcomm/scripts/build.sh --enable_linux_embedded
# Android target for release build
./backends/qualcomm/scripts/build.sh --release
```

**On Windows platform**, use the PowerShell script [`build.ps1`](https://github.com/pytorch/executorch/blob/main/backends/qualcomm/scripts/build.ps1) for the building instructions. Both Windows x64 and ARM64 architectures are supported.
Here's the example usage
```powershell
cd $env:EXECUTORCH_ROOT
# Generate both Windows x64 and ARM64 target libraries
.\backends\qualcomm\scripts\build.ps1 -Release
# Generate only Windows x64 target libraries
.\backends\qualcomm\scripts\build.ps1 -SkipArm64Windows -Release
# Generate only Windows ARM64 target libraries
.\backends\qualcomm\scripts\build.ps1 -SkipX86Windows -Release
```

> **Notes**
>
> The script supports building both x64 and cross-compiling ARM64 target artifacts on Windows x64 host. After the build completes, the ARM64 libraries and executables can be copied to a Windows on Snapdragon (WoS) device using `scp`.
> This allows a `.pte` generated on Windows x64 host to be executed on WoS device.

## Flexible Context Binary for multiple HTP SoCs

A normal offline QNN context binary is specific to one SoC. A Flexible Context
Binary (FCB) is one offline-prepared HTP DLC containing one context for each
specified SoC. Use FCB when the same model must ship as one artifact to a known
set of HTP devices. The QNN runtime selects the device-compatible context from
the DLC. FCB requires QNN SDK version 2.48 or later.

FCB is created by passing paired lists to
`generate_qnn_executorch_compiler_spec`. Each position describes one target:

```python
from executorch.backends.qualcomm.serialization.qc_schema import QcomChipset
from executorch.backends.qualcomm.utils.utils import (
    generate_htp_compiler_spec,
    generate_qnn_executorch_compiler_spec,
)

compiler_specs = generate_qnn_executorch_compiler_spec(
    soc_model=[QcomChipset.SM8650, QcomChipset.SM8750],
    backend_options=[
        generate_htp_compiler_spec(use_fp16=False),
        generate_htp_compiler_spec(use_fp16=False),
    ],
)
```

The resulting compiler specs are used with the ordinary QNN lowering flow. For
an end-to-end real-model example, including optional ADB execution and ImageNet
accuracy evaluation, run:

```bash
python -m examples.qualcomm.util_scripts.fcb \
  --model resnet50 \
  --use_fp16 \
  --soc_models SM8650 SM8750 \
  --dataset /path/to/imagenet-mini-val/val \
  --devices <device-on-SM8650> <device-on-SM8750> \
  --build_folder build-android
```

### Quantized FCB

`QnnQuantizer` and `make_quantizer` accept either a single SoC or the FCB
target list. For an FCB list, the quantizer validates annotations and loads
backend operator constraints for the target with the lowest HTP architecture.
This produces quantization valid for every requested target under HTP's
backward-compatibility guarantee. The compiler still receives the complete list
and creates one context per target.

```python
from executorch.backends.qualcomm.export_utils import make_quantizer
from executorch.backends.qualcomm.quantizer.quantizer import QuantDtype
from executorch.backends.qualcomm.serialization.qc_schema import QcomChipset
from executorch.backends.qualcomm.utils.utils import (
    generate_htp_compiler_spec,
    generate_qnn_executorch_compiler_spec,
)
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

soc_models = [QcomChipset.SM8550, QcomChipset.SM8750]
quantizer = make_quantizer(
    quant_dtype=QuantDtype.use_8a8w,
    per_channel_conv=True,
    soc_model=soc_models,
)
prepared_model = prepare_pt2e(
    torch.export.export(model, example_inputs, strict=True).module(), quantizer
)
prepared_model(*example_inputs)  # Replace with representative calibration data.
quantized_model = convert_pt2e(prepared_model)

compiler_specs = generate_qnn_executorch_compiler_spec(
    soc_model=soc_models,
    backend_options=[
        generate_htp_compiler_spec(use_fp16=False) for _ in soc_models
    ],
)
```

An end-to-end ResNet50 example uses this flow:

```bash
python -m examples.qualcomm.util_scripts.fcb \
  --model resnet50 \
  --soc_models SM8550 SM8750 \
  --dataset /path/to/imagenet-mini-val/val \
  --devices <device-on-SM8550> <device-on-SM8750> \
  --build_folder build-android
```

The same entry point can compare FCB reference-weight sharing and multi-graph
weight sharing:

```bash
python -m examples.qualcomm.util_scripts.fcb \
  --model weight_sharing \
  --soc_models SM8650 SM8750 \
  --devices <device-on-SM8650> <device-on-SM8750> \
  --build_folder build-android
```

### Restrictions

- FCB requires at least two distinct targets; `soc_model` and `backend_options`
  must be equal-length lists.
- Every target must use the HTP backend. GPU, LPAI, and online preparation are
  unsupported.
- `fcb_reference_weight_sharing` is enabled by default. It deduplicates weights
  only while host AOT appends contexts to the FCB DLC; it is not a runtime
  setting. (Note that `use_weight_sharing` is a separate HTP option that addresses
  different sharing scenarios. When FCB reference-weight sharing is enabled, its
  incremental benefit of enabling `use_weight_sharing` may be limited.)
- Reference-weight sharing might conflict with DLBC. Set
  `fcb_reference_weight_sharing=False` when any target enables `use_dlbc`.
- An FCB DLC can contain only one context binary per target SoC. Including multiple
  backend options for the same SoC in an FCB is unsupported.

FCB has device coverage only for the requested SoCs. Deploying the artifact to
an SoC omitted from the target list is unsupported.


## Deploying and running on device

### AOT compile a model

Refer to [this script](https://github.com/pytorch/executorch/blob/main/examples/qualcomm/scripts/deeplab_v3.py) for the exact flow.
We use deeplab-v3-resnet101 as an example in this tutorial.
Run below commands to compile on Linux platform:

```bash
cd $EXECUTORCH_ROOT

python -m examples.qualcomm.scripts.deeplab_v3 --build_folder build-android --soc_model SM8550 --compile_only --download
```

For Windows x64 and ARM64 platforms, run the following commands for the AOT compilation:

```powershell
cd $env:EXECUTORCH_ROOT
python -m examples.qualcomm.scripts.deeplab_v3 --build_folder build-x86_64-windows --soc_model SC8380XP --compile_only --download
```

> **Notes**
>
> AOT compilation on Windows on ARM64 (WoA) device currently relies on an AMD64 Python environment running under x64 emulation, since some AOT dependencies are not yet distributed as ARM64 prebuilt wheels.

You might see something like below:

```
Completed stage: Finalizing Graph Sequence (8966 us)
Starting stage: Completion
Completed stage: Completion (1388 us)
[INFO] [Qnn ExecuTorch]: Destroy Qnn context
[INFO] [Qnn ExecuTorch]: Destroy Qnn device
[INFO] [Qnn ExecuTorch]: Destroy Qnn backend
```

The compiled model is `./deeplab_v3/dlv3_qnn.pte`.

Note that the model is compiled for specific backend (e.g., HTP), so you can specify the target backend via `--backend gpu` or `--backend lpai`. If not specified, it will be default to HTP.


### Test model inference on Linux x64 host with QNN HTP emulator / QNN LPAI emulator

Before deploying a model to a physical device, inference execution can be tested and validated on a Linux x64 host using the HTP / LPAI emulator.

To run the HTP emulator / LPAI emulator, the dynamic linker needs to access QNN libraries and `libqnn_executorch_backend.so`.
We set the below two paths to `LD_LIBRARY_PATH` environment variable:
  1. `$QNN_SDK_ROOT/lib/x86_64-linux-clang/`
  2. `$EXECUTORCH_ROOT/build-x86/lib/`

The first path is for QNN libraries including emulator. It has been configured in the AOT compilation section.

The second path is for `libqnn_executorch_backend.so`.

So, we can run `./deeplab_v3/dlv3_qnn.pte` by:
```bash
cd $EXECUTORCH_ROOT
export LD_LIBRARY_PATH=$EXECUTORCH_ROOT/build-x86/lib/:$LD_LIBRARY_PATH
build-x86/examples/qualcomm/executor_runner/qnn_executor_runner --model_path ./deeplab_v3/dlv3_qnn.pte
```

We should see some outputs like the below. Note that the emulator can take some time to finish.
```bash
I 00:00:00.174364 executorch:qnn_executor_runner.cpp:416] Method loaded.
E 00:00:00.179250 executorch:method.cpp:1373] Output 0 is memory planned, or is a constant. Cannot override the existing data pointer.
I 00:00:00.179264 executorch:qnn_executor_runner.cpp:473] ignoring error from set_output_data_ptr(): 0x2
E 00:00:00.183296 executorch:method.cpp:1373] Output 1 is memory planned, or is a constant. Cannot override the existing data pointer.
I 00:00:00.183305 executorch:qnn_executor_runner.cpp:473] ignoring error from set_output_data_ptr(): 0x2
I 00:00:00.183310 executorch:qnn_executor_runner.cpp:479] Inputs prepared.
I 00:00:00.184008 executorch:qnn_executor_runner.cpp:684] Input list not provided. Inputs prepared with default values set.
I 00:01:19.663283 executorch:qnn_executor_runner.cpp:695] Model executed successfully.
I 00:01:19.663299 executorch:qnn_executor_runner.cpp:698] Perform 0 inferences for warming up
I 00:01:53.881349 executorch:qnn_executor_runner.cpp:715] 1 inferences took 34218.046000 ms, avg 34218.046000 ms
I 00:01:53.881426 executorch:qnn_executor_runner.cpp:727] Write etdump to etdump.etdp, Size = 576
[INFO] [Qnn ExecuTorch]: Destroy Qnn context
[INFO] [Qnn ExecuTorch]: Destroy Qnn device
[INFO] [Qnn ExecuTorch]: Destroy Qnn backend
```

### Test model inference on Windows x64 host with QNN HTP emulator / QNN LPAI emulator

Unlike Linux, which set `LD_LIBRARY_PATH` to access shared libraries, Windows uses the `$env:PATH` environment variable. To enable runtime loading of `qnn_executorch_backend.dll`, ensure that it is discoverable by the Windows DLL loader.

This can be achieved by either:
- Placing `qnn_executorch_backend.dll` in the same directory as `qnn_executor_runner.exe`; or
- Adding the directory containing `qnn_executorch_backend.dll` to `$env:PATH` environment variable.

The generated artifacts can be found at:
- `$env:EXECUTORCH_ROOT\build-x86_64-windows\examples\qualcomm\executor_runner\Release\qnn_executor_runner.exe`
- `$env:EXECUTORCH_ROOT\build-x86_64-windows\backends\qualcomm\Release\qnn_executorch_backend.dll`

To add the directory containing `qnn_executorch_backend.dll` to the `$env:PATH` environment variable:
```powershell
$env:PATH="$env:EXECUTORCH_ROOT\build-x86_64-windows\backends\qualcomm\Release;$env:PATH"
```

Once configured, `qnn_executorch_backend.dll` will be accessed by `qnn_executor_runner.exe` at runtime.

To test the model inference on Windows x64 host with QNN HTP emulator / QNN LPAI emulator:
```powershell
cd $env:EXECUTORCH_ROOT\build-x86_64-windows\examples\qualcomm\executor_runner\Release
.\qnn_executor_runner.exe --model_path $env:EXECUTORCH_ROOT\deeplab_v3\dlv3_qnn.pte
```

### Run model inference on Android smartphone with Qualcomm SoCs

***Step 1***. We need to push required QNN libraries to the device.

```bash
# make sure you have write-permission on below path.
DEVICE_DIR=/data/local/tmp/executorch_qualcomm_tutorial/
adb shell "mkdir -p ${DEVICE_DIR}"
```
#### For HTP
```bash
adb push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnHtp.so ${DEVICE_DIR}
adb push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnSystem.so ${DEVICE_DIR}
adb push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnHtpV69Stub.so ${DEVICE_DIR}
adb push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnHtpV73Stub.so ${DEVICE_DIR}
adb push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnHtpV75Stub.so ${DEVICE_DIR}
adb push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnHtpV79Stub.so ${DEVICE_DIR}
adb push ${QNN_SDK_ROOT}/lib/hexagon-v69/unsigned/libQnnHtpV69Skel.so ${DEVICE_DIR}
adb push ${QNN_SDK_ROOT}/lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so ${DEVICE_DIR}
adb push ${QNN_SDK_ROOT}/lib/hexagon-v75/unsigned/libQnnHtpV75Skel.so ${DEVICE_DIR}
adb push ${QNN_SDK_ROOT}/lib/hexagon-v79/unsigned/libQnnHtpV79Skel.so ${DEVICE_DIR}
```
#### For GPU
```bash
adb push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnGpu.so ${DEVICE_DIR}
```

#### For LPAI
```bash
adb push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnLpai.so ${DEVICE_DIR}
adb push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnLpaiStub.so ${DEVICE_DIR}
adb push ${QNN_SDK_ROOT}/lib/aarch64-android/libQnnSystem.so ${DEVICE_DIR}
# Make sure the skel lib is signed for LPAI backend.
adb push ${QNN_SDK_ROOT}/lib/lpai-v6/signed/libQnnLpaiSkel.so ${DEVICE_DIR}
```

***Step 2***.  We also need to indicate dynamic linkers on Android and Hexagon
where to find these libraries by setting `ADSP_LIBRARY_PATH` and `LD_LIBRARY_PATH`.
So, we can run `qnn_executor_runner` like

```bash
adb push ./deeplab_v3/dlv3_qnn.pte ${DEVICE_DIR}
adb push ${EXECUTORCH_ROOT}/build-android/examples/qualcomm/executor_runner/qnn_executor_runner ${DEVICE_DIR}
adb push ${EXECUTORCH_ROOT}/build-android/backends/qualcomm/libqnn_executorch_backend.so ${DEVICE_DIR}
adb shell "cd ${DEVICE_DIR} \
           && export LD_LIBRARY_PATH=${DEVICE_DIR} \
           && export ADSP_LIBRARY_PATH=${DEVICE_DIR} \
           && ./qnn_executor_runner --model_path ./dlv3_qnn.pte"
```

You should see something like below:

```
I 00:00:00.257354 executorch:qnn_executor_runner.cpp:213] Method loaded.
I 00:00:00.323502 executorch:qnn_executor_runner.cpp:262] ignoring error from set_output_data_ptr(): 0x2
I 00:00:00.357496 executorch:qnn_executor_runner.cpp:262] ignoring error from set_output_data_ptr(): 0x2
I 00:00:00.357555 executorch:qnn_executor_runner.cpp:265] Inputs prepared.
I 00:00:00.364824 executorch:qnn_executor_runner.cpp:414] Model executed successfully.
I 00:00:00.364875 executorch:qnn_executor_runner.cpp:425] Write etdump to etdump.etdp, Size = 424
[INFO] [Qnn ExecuTorch]: Destroy Qnn backend parameters
[INFO] [Qnn ExecuTorch]: Destroy Qnn context
[INFO] [Qnn ExecuTorch]: Destroy Qnn backend
```

The model is merely executed. If we want to feed real inputs and get model outputs, we can use
```bash
cd $EXECUTORCH_ROOT
# android
python -m examples.qualcomm.scripts.deeplab_v3 --build_folder build-android --soc_model SM8550 --download --device <device_serial>
# (optional) linux embedded
python -m examples.qualcomm.scripts.deeplab_v3 --build_folder build-oe-linux --soc_model SXR1230P --download --device <device_serial> --target aarch64-oe-linux-gcc9.3
```
The `<device_serial>` can be found by `adb devices` command.

After the above command, pre-processed inputs and outputs are put in `$EXECUTORCH_ROOT/deeplab_v3` and `$EXECUTORCH_ROOT/deeplab_v3/outputs` folder.

The command-line arguments are written in [utils.py](https://github.com/pytorch/executorch/blob/main/examples/qualcomm/utils.py#L139).
The model, inputs, and output location are passed to `qnn_executorch_runner` by `--model_path`, `--input_list_path`, and `--output_folder_path`.

### Run model inference on Windows on Snapdragon (WoS) with Qualcomm SoCs

Before running inference on Windows on Snapdragon (WoS) with Qualcomm SoCs, ensure that `qnn_executorch_backend.dll` and all required QNN libraries are discoverable by the Windows loader. This can be achieved by either:
- Copying `qnn_executorch_backend.dll` and the required QNN libraries into the same directory as `qnn_executor_runner.exe`; or
- Adding the directories containing these libraries to the `$env:PATH` environment variable.

The generated artifacts can be found at:
- `$env:EXECUTORCH_ROOT\build-arm64-windows\examples\qualcomm\executor_runner\Release\qnn_executor_runner.exe`
- `$env:EXECUTORCH_ROOT\build-arm64-windows\backends\qualcomm\Release\qnn_executorch_backend.dll`

Depending on the selected QNN backend, the corresponding QNN libraries can be found under:

```powershell
# For HTP
$env:QNN_SDK_ROOT\lib\aarch64-windows-msvc\QnnHtp.dll
$env:QNN_SDK_ROOT\lib\aarch64-windows-msvc\QnnSystem.dll
$env:QNN_SDK_ROOT\lib\aarch64-windows-msvc\QnnHtpV69Stub.dll
$env:QNN_SDK_ROOT\lib\aarch64-windows-msvc\QnnHtpV73Stub.dll
$env:QNN_SDK_ROOT\lib\aarch64-windows-msvc\QnnHtpV75Stub.dll
$env:QNN_SDK_ROOT\lib\aarch64-windows-msvc\QnnHtpV79Stub.dll
$env:QNN_SDK_ROOT\lib\hexagon-v69\unsigned\libQnnHtpV69Skel.so
$env:QNN_SDK_ROOT\lib\hexagon-v73\unsigned\libQnnHtpV73Skel.so
$env:QNN_SDK_ROOT\lib\hexagon-v75\unsigned\libQnnHtpV75Skel.so
$env:QNN_SDK_ROOT\lib\hexagon-v79\unsigned\libQnnHtpV79Skel.so
```

```powershell
# For GPU
$env:QNN_SDK_ROOT\lib\aarch64-windows-msvc\QnnGpu.dll
```

```powershell
# For LPAI
$env:QNN_SDK_ROOT\lib\aarch64-windows-msvc\QnnLpai.dll
$env:QNN_SDK_ROOT\lib\aarch64-windows-msvc\QnnLpaiStub.dll
$env:QNN_SDK_ROOT\lib\aarch64-windows-msvc\QnnSystem.dll
# Make sure the skel lib is signed for LPAI backend.
$env:QNN_SDK_ROOT\lib\lpai-v6\signed\libQnnLpaiSkel.so
```

Once configured, `qnn_executorch_backend.dll` and the required QNN libraries can be accessed by `qnn_executor_runner.exe` at runtime.

To test the model inference on Windows on Snapdragon (WoS) with Qualcomm SoCs:
```powershell
cd $env:EXECUTORCH_ROOT
.\qnn_executor_runner.exe --model_path .\deeplab_v3\dlv3_qnn.pte
```

### Export a Hugging Face LLM

`executorch.backends.qualcomm.utils.hf_static` traces a Hugging Face decoder with HF's static-cache exporter and lowers it to QNN. Float programs keep HF's float caches (contract version 1); quantized programs store their caches in the NPU layout of version 2 (`--float_caches` keeps version 1). The following is an export configuration example, not a device-validation or performance result:

```bash
python -m executorch.backends.qualcomm.utils.hf_static \
    --model Qwen/Qwen3-0.6B --soc_model SM8750 --max_seq_len 1024 \
    --quantize --hybrid --output qwen3.pte
```

Each step keeps HF's static-cache interface: token IDs, attention masks, position IDs and full K/V caches in; logits and the same caches updated in place out. The one adaptation is fixed shapes: fixed-length methods and a padding / counter protocol replace HF's single variable-length `forward`, because Hexagon Tensor Processor (HTP) execution needs static shapes. This adaptation is labeled `hf_static` v1.

`export_hf_static()` produces `decode` (one token) and optionally `prefill` (`prefill_len` tokens), sharing weights and cache buffers. The command above adds `prefill` with `--hybrid`. Cache rows are written by CPU kernels into runner-owned buffers. A runner must follow the [version-1 contract](llm-hf-static-io-contract.md), including fixed query lengths, padding rows in sliding masks, absolute counters and reset; matching HF's tensor order alone is not sufficient.

ExecuTorch's LLM runner uses `HfStaticIOManager` without a transformers dependency. HF's own Python runner can load these programs only with `transformers.exporters.register_io_contract`, which exists only in a local transformers branch for this work, not stock transformers. ExecuTorch guards that hook import with `try` / `except ImportError`: importing `executorch.extension.llm.io_contracts` registers the Python adapters only when the hook is available. Without it, registration is skipped and stock HF loading is not enabled. Python native bindings may clone returned outputs; a zero-copy Python host API is not claimed.

KV-cache policies, including eviction, long-context handling, reset and fork, belong in the runner's IOManager, not the QNN backend or exporter. This series implements fixed-shape execution and reset. Cache inspection and adopt / fork / evict hooks are follow-up work, not APIs provided by the current IOManager.

Float programs (`hf_static` v1) use float32 / float16 caches. Quantized programs default to `hf_static` v2: uint16 caches in the encoding attention reads, offset to HTP's unsigned type, keys stored `[1, H, D, L]`, context-length caches for sliding layers, and uint16 logits; see [version 2](llm-hf-static-io-contract.md#version-2-the-npu-cache-layout). Auto attention uses split for decode, per-head attention for quantized prefill and concat for floating-point prefill.

For the transformers export used here, the Python branch that shifts HF's sliding cache once full is traced away. `hf_static` replaces those writes and determines sliding layers from model configuration. A prompt method must not exceed the smallest sliding cache length. Padding rows in a window mask are all-false, so the shift counts real tokens only. See the [counter and padding protocol](llm-hf-static-io-contract.md#positions-counters-and-padding), including the counter difference from HF eager state. These model window writes do not supply a general runner eviction policy.

**Validation boundary:** CPU tests cover graph correctness (greedy equality with HF, including sliding windows and both key layouts). Device results for both contract versions are summarized in the contract document; other models, contexts and SoCs need their own validation.

### Run [Android LlamaDemo](https://github.com/meta-pytorch/executorch-examples/tree/main/llm/android/LlamaDemo) with QNN backend

`$DEMO_APP` refers to the root of the executorch android demo, i.e., the directory containing `build.gradle.kts`.

***Step 1***: Rebuild ExecuTorch AAR

```bash
# Build the AAR
cd $EXECUTORCH_ROOT
export BUILD_AAR_DIR=$EXECUTORCH_ROOT/aar-out
./scripts/build_android_library.sh
```

***Step 2***: Copy AAR to Android Project

```bash
cp $EXECUTORCH_ROOT/aar-out/executorch.aar \
   $DEMO_APP/app/libs/executorch.aar
```

***Step 3***: Build Android APK

```bash
cd $DEMO_APP
./gradlew clean assembleDebug -PuseLocalAar=true
```

***Step 4***: Install on Device

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

***Step 5***: Push model

```bash
adb shell mkdir -p /data/local/tmp/llama
adb push model.pte /data/local/tmp/llama
adb push tokenizer.bin /data/local/tmp/llama
```

***Step 6***: Run the Llama Demo

- Open the App on Android
- Select `QUALCOMM` backend
- Select `model.pte` Model
- Select `tokenizer.bin` Tokenizer
- Select Model Type
- Click LOAD MODEL
- It should show `Successfully loaded model.`


#### Verification Steps

***Step 1***. Verify AAR Contains Your Changes

```bash
# Check for debug strings in the AAR
unzip -p $DEMO_APP/app/libs/executorch.aar jni/arm64-v8a/libexecutorch.so | \
  strings | grep "QNN"   # Replace "QNN" with your actual debug string if needed
```

If found, your changes are in the AAR.

***Step 2***. Verify APK Contains Correct Libraries

```bash
# Check QNN library version in APK
cd $DEMO_APP
unzip -l app/build/outputs/apk/debug/app-debug.apk | grep "libQnnHtp.so"
```

This prints the single `arm64-v8a/libQnnHtp.so` entry bundled from the
`com.qualcomm.qti:qnn-runtime` artifact. Expected size for QNN 2.51.0:
~4,158,496 bytes.

***Step 3***. Monitor Logs During Model Loading

```bash
adb logcat -c
adb logcat | grep -E "ExecuTorch"
```

#### Common Issues and Solutions

##### Issue 1: Error 18 (InvalidArgument)

- **Cause**: Wrong parameter order in Runner constructor or missing QNN config

- **Solution**: Check `$EXECUTORCH_ROOT/examples/qualcomm/oss_scripts/llama/runner/runner.h` for the correct constructor signature.

##### Issue 2: Error 1 (Internal) with QNN API Version Mismatch

- **Symptoms**:

    ```
    W [Qnn ExecuTorch]: Qnn API version 2.33.0 is mismatched
    E [Qnn ExecuTorch]: Using newer context binary on old SDK
    E [Qnn ExecuTorch]: Can't create context from binary. Error 5000
    ```

- **Cause**: Model compiled with QNN SDK version X but APK uses QNN runtime version Y

- **Solution**:
    - Update `build.gradle.kts` with matching QNN runtime version

    > **Note:** The version numbers below (`2.33.0` and `2.37.0`) are examples only. Please check for the latest compatible QNN runtime version or match your QNN SDK version to avoid API mismatches.

    **Before**:
    ```kotlin
    implementation("com.qualcomm.qti:qnn-runtime:2.33.0")
    ```
    
    **After**:
    ```kotlin
    implementation("com.qualcomm.qti:qnn-runtime:2.37.0")
    ```

    - Or recompile model with matching QNN SDK version

##### Issue 3: Native Code Changes Not Applied

- **Symptoms**:
    - Debug logs don't appear
    - Behavior doesn't change

- **Cause**:
    - Gradle using Maven dependency instead of local AAR

- **Solution**:
    - Always build with `-PuseLocalAar=true` flag

##### Issue 4: Logs Not Appearing

- **Cause**: Wrong logging tag filter

- **Solution**: QNN uses "ExecuTorch" tag:

    ```bash
    adb logcat | grep "ExecuTorch"
    ```

##### Issue 5: fp16 model compiles, then the DSP stops responding (err 1003 / 1007 / 1011)

- **Symptoms**: lowering succeeds, but the first execution never returns and fails
  after a constant ~10 s with a transport error rather than a graph error:

    ```
    [ERROR] QnnDsp <E> DspTransport call failed, error 0x00000010
    [ERROR] QnnDsp <E> skelExecute call failed with err 1003
    [ERROR] QnnDsp <E> Graph forward failed in execution with err 1003
    ```

  A fixed interval is the signature of an RPC/watchdog timeout, not of slow
  arithmetic. The error codes are `QNN_COMMON_ERROR_SYSTEM*`, not
  `QNN_GRAPH_ERROR_*`, so QNN is not rejecting the graph.

- **Cause**: a convolution with a large `dilation` and many input channels that
  HTP could not tile into VTCM. Reported for a single
  `Conv2d(960, 256, 3, padding=36, dilation=36)` on a `(1, 960, 65, 65)` input on
  an 8 MB-VTCM part. The quantized path rejects the same shape at compile time
  with `not sufficiently tiled to fit in TCM`, but the fp16 path performs no such
  check and emits a context binary that cannot execute. Tracked as
  [#23096](https://github.com/pytorch/executorch/issues/23096).

- **Diagnosis**: the partitioner logs a warning naming the convolution when its
  weights plus one output pixel's receptive field exceed the SoC's VTCM. The
  warning is advisory, not a defect report: the estimate behind it ignores that
  the backend can also tile along input and output channels, so it fires on some
  convolutions that run correctly. The operator is still delegated either way.
  Treat it as a starting point when a model does fail as above, not as a problem
  to fix on its own. The warning is a temporary workaround for an open backend
  defect: the estimate behind it comes from measurements on QAIRT 2.49 with
  8 MB-VTCM parts, not from a documented backend constraint. Both the warning and
  this entry are expected to be removed once HTP performs the TCM-fit check on
  the fp16 path; `test_dilated_conv_tcm_fit_sentinel` is an `xfail(strict=True)`
  guard that starts failing when that happens.

- **Solution**: split the convolution along its input channels and sum the
  results. This is mathematically identical, since convolution is linear in the
  input-channel axis, and it lets the backend tile each part:

    ```
    # instead of:  nn.Conv2d(960, 256, 3, padding=36, dilation=36, bias=False)
    self.convs = nn.ModuleList([
        nn.Conv2d(480, 256, 3, padding=36, dilation=36, bias=False)
        for _ in range(2)
    ])
    ...
    out = self.convs[0](x[:, :480]) + self.convs[1](x[:, 480:])
    ```

  Quantizing the model also avoids the crash, though on some SDK versions the
  same shape then fails at compile time instead.

##### Issue 6: fp16 model fails to load with a missing CPU operator

- **Symptoms**: a model lowered for HTP in fp16 fails to load on a runtime built
  from a hand-written operator list, because an operator such as `aten::sin.out`
  or `aten::mul.out` is missing.

- **Cause**: float16 cannot hold a large positional angle precisely, like the
  `t * freqs` of a timestep embedding. So in HTP fp16, the `TagPositionalSinCos`
  pass keeps such float32 sin and cos ops, and the ops that build their angle,
  on CPU, where their float ops compute in float32. This includes Fourier
  features of a graph input, like `sin(x[..., None] * freqs)`. A sin or cos
  stays in the delegate when it, or an op that builds its angle, has more than
  262144 (1024 times 256) elements, or a reduction that builds its angle reads
  more. This limit holds for each sin or cos on its own. A dynamic size counts
  with its largest value, so export it with a max, like `Dim("n", max=1024)`,
  for the pass to apply. The runtime then needs the CPU kernels of the moved
  ops. The pass logs a warning when it does this.

- **Solution**: the moved ops can include `cos`, `add`, `exp`, `arange`, casts,
  and for integer positions `cumsum` and comparisons, not only the 2 above. So
  build the runtime's operator list from the lowered program, with
  `EXECUTORCH_SELECT_OPS_MODEL` (see
  [Kernel Library Selective Build](kernel-library-selective-build.md)). Or keep
  these ops in the delegate if fp16 is precise enough for the model:

    ```python
    from executorch.backends.qualcomm._passes import TagPositionalSinCos
    from executorch.backends.qualcomm._passes.qnn_pass_manager import (
        get_qnn_pass_manager_cls,
    )
    from executorch.backends.qualcomm.utils.constants import QCOM_PASS_ACTIVATE_KEY
    from executorch.backends.qualcomm.utils.utils import (
        to_edge_transform_and_lower_to_qnn,
    )

    passes_job = get_qnn_pass_manager_cls().get_capture_program_passes()
    passes_job[TagPositionalSinCos][QCOM_PASS_ACTIVATE_KEY] = False
    edge = to_edge_transform_and_lower_to_qnn(
        model, example_inputs, compiler_specs, passes_job=passes_job
    )
    ```

  The QNN FP16 recipe takes the same `passes_job`, one for every method.

## Supported model list

Please refer to `$EXECUTORCH_ROOT/examples/qualcomm/scripts/` and `$EXECUTORCH_ROOT/examples/qualcomm/oss_scripts/` to the list of supported models.

Each script demonstrates:
- Model export (torch.export)
- Quantization (PTQ/QAT)
- Lowering and compilation to QNN delegate

Deployment on device or HTP emulator

## How to Support a Custom Model in HTP Backend

### Step-by-Step Implementation Guide

Please reference [the simple example](https://github.com/pytorch/executorch/blob/main/examples/qualcomm/scripts/export_example.py) and [more complicated examples](https://github.com/pytorch/executorch/tree/main/examples/qualcomm/scripts) for reference
#### Step 1: Prepare Your Model
```python
import torch

# Initialize your custom model
model = YourModelClass().eval()  # Your custom PyTorch model

# Create example inputs (adjust shape as needed)
example_inputs = (torch.randn(1, 3, 224, 224),)  # Example input tensor
```

#### Step 2: [Optional] Quantize Your Model
Choose between quantization approaches, post training quantization (PTQ) or quantization aware training (QAT):
```python
from executorch.backends.qualcomm.quantizer.quantizer import QnnQuantizer
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, prepare_qat_pt2e, convert_pt2e

quantizer = QnnQuantizer()
m = torch.export.export(model, example_inputs, strict=True).module()

# PTQ (Post-Training Quantization)
if quantization_type == "ptq":
    prepared_model = prepare_pt2e(m, quantizer)
    # Calibration loop would go here
    prepared_model(*example_inputs)

# QAT (Quantization-Aware Training)
elif quantization_type == "qat":
    prepared_model = prepare_qat_pt2e(m, quantizer)
    # Training loop would go here
    for _ in range(training_steps):
        prepared_model(*example_inputs)

# Convert to quantized model
quantized_model = convert_pt2e(prepared_model)
```

The `QNNQuantizer` is configurable, with the default setting being **8a8w**. For advanced users, refer to the [`QnnQuantizer`](https://github.com/pytorch/executorch/blob/main/backends/qualcomm/quantizer/quantizer.py) documentation for details.

##### Supported Quantization Schemes
- **8a8w** (default)
- **16a16w**
- **16a8w**
- **16a4w**
- **16a4w_block**

##### Customization Options
- **Per-node annotation**: Use `custom_quant_annotations`.
- **Per-module (`nn.Module`) annotation**: Use `submodule_qconfig_list`.

##### Additional Features
- **Node exclusion**: Discard specific nodes via `discard_nodes`.
- **Blockwise quantization**: Configure block sizes with `block_size_map`.


For practical examples, see [`test_qnn_delegate.py`](https://github.com/pytorch/executorch/blob/main/backends/qualcomm/tests/test_qnn_delegate.py).


#### Step 3: Configure Compile Specs
During this step, you will need to specify the target SoC, data type, and other QNN compiler spec.
```python
from executorch.backends.qualcomm.utils.utils import (
    generate_qnn_executorch_compiler_spec,
    generate_htp_compiler_spec,
    QcomChipset,
    to_edge_transform_and_lower_to_qnn,
)

# HTP Compiler Configuration
backend_options = generate_htp_compiler_spec(
    use_fp16=not quantized,  # False for quantized models
)

# QNN Compiler Spec
compile_spec = generate_qnn_executorch_compiler_spec(
    soc_model=QcomChipset.SM8650,  # Your target SoC
    backend_options=backend_options,
)
```
#### Step 4: Lower and Export the Model
```python
# Lower to QNN backend
delegated_program = to_edge_transform_and_lower_to_qnn(
    quantized_model if quantized else model,
    example_inputs,
    compile_spec
)

# Export to ExecuTorch format
executorch_program = delegated_program.to_executorch()

# Save the compiled model
model_name = "custom_model_qnn.pte"
with open(model_name, "wb") as f:
    f.write(executorch_program.buffer)
print(f"Model successfully exported to {model_name}")
```

## Deep Dive

### Partitioner API

The **QnnPartitioner** identifies and groups supported subgraphs for execution on the QNN backend.  
It uses `QnnOperatorSupport` to check node-level compatibility with the Qualcomm backend via QNN SDK APIs.

The partitioner tags supported nodes with a `delegation_tag` and handles constants, buffers, and mutable states appropriately.
Please checkout [QNNPartitioner](https://github.com/pytorch/executorch/blob/main/backends/qualcomm/partition/qnn_partitioner.py#L125) for the latest changes. It mostly supports the following 4 inputs, and only compile spec is required
```python
class QnnPartitioner(Partitioner):
    """
    QnnPartitioner identifies subgraphs that can be lowered to QNN backend, by tagging nodes for delegation,
    and manages special cases such as mutable buffers and consumed constants.
    """

    def __init__(
        self,
        compiler_specs: List[CompileSpec],
        skip_node_id_set: set = None,
        skip_node_op_set: set = None,
        skip_mutable_buffer: bool = False,
    ):
        ...
```

### Quantization
Quantization in the QNN backend supports multiple data bit-widths and training modes (PTQ/QAT).
The QnnQuantizer defines quantization configurations and annotations compatible with Qualcomm hardware.

Supported schemes include:
- 8a8w (default)
- 16a16w
- 16a8w
- 16a4w
- 16a4w_block


Highlights:
- QuantDtype enumerates bit-width combinations for activations and weights.
- ModuleQConfig manages per-layer quantization behavior and observers.
- QnnQuantizer integrates with PT2E prepare/convert flow to annotate and quantize models.

Supports:

- Per-channel and per-block quantization

- Custom quant annotation via custom_quant_annotations

- Skipping specific nodes or ops

- Per-module customization via submodule_qconfig_list

For details, see: backends/qualcomm/quantizer/quantizer.py

Known limitation: with 16a16w, per-channel int16 conv weights make the derived
int32 bias scale too small, which can severely reduce accuracy
([#23108](https://github.com/pytorch/executorch/issues/23108)). For this reason
`make_quantizer` defaults `per_channel_conv` to `False` for `QuantDtype.use_16a16w`.
Passing `per_channel_conv=True` explicitly is still allowed, but the quantizer warns.

### Operator Support
[The full operator support matrix](https://github.com/pytorch/executorch/tree/main/backends/qualcomm/builders#operator-support-status) is tracked and frequently updated in the ExecuTorch repository.

It lists:
- Supported PyTorch ops (aten.*, custom ops)
- Planned ops
- Deprecated ops

This matrix directly corresponds to the implementations in: [executorch/backends/qualcomm/builders/node_visitors/*.py](https://github.com/pytorch/executorch/tree/main/backends/qualcomm/builders)

### Custom Ops Support

The QNN backend supports custom PyTorch operators with the op package mechanism.
See the [custom op tutorial](https://github.com/pytorch/executorch/tree/main/examples/qualcomm/custom_op) for the full end-to-end flow. It covers:

- Defining a custom PyTorch op (single-output and multi-output)
- Writing and building a QNN op package (XML and Op Implementation)
- Registering the op package with ExecuTorch via `QnnCustomOpPackageBuilder`
- Annotating custom ops for quantization via `CustomOpsQuantAnnotator` / `IOQuantConfig`

## FAQ

If you encounter any issues while reproducing the tutorial, please file a github
[issue](https://github.com/pytorch/executorch/issues) on ExecuTorch repo and tag use `#qcom_aisw` tag

 ### Debugging tips
 - Before trying any complicated models, try out [a simple model example](https://github.com/pytorch/executorch/tree/main/examples/qualcomm#simple-examples-to-verify-the-backend-is-working) and see if it works on your device.
