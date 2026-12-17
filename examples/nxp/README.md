# ExecuTorch Neutron Backend examples
This directory contains examples demonstrating the use of ExecuTorch AoT flow to convert a PyTorch model to ExecuTorch
format and delegate the model computation to eIQ Neutron NPU using the eIQ Neutron Backend.

## Layout
* `executor_runner` - contains utility to run compiled ExecuTorch programs on Neutron Backend.
* `experimental/` - contains CifarNet model example.
* `models` - demo models instantiation used in examples.
* `aot_neutron_compile.py` - script with end-to-end ExecuTorch AoT Neutron Backend workflow.
* `README.md` - this file.
* `run.sh` - utility script to build nxp_executor_runner, convert example model and run it on NSYS.
* `run_aot_example.sh` - utility script to launch _aot_neutron_compile.py_. Primarily for CI purpose. 
* `setup.sh` - setup script to install Neutron Backend dependencies.

## Setup
Please finish tutorial [Getting Started with ExecuTorch](https://docs.pytorch.org/executorch/main/getting-started.html).

Run the setup.sh script to install the neutron-converter:
```commandline
$ ./examples/nxp/setup.sh
```

## Supported models
* CifarNet
* MobileNetV2
* MLPerfTinyAnomalyDetection
* MLPerfTinyImageClassification
* MLPerfTinyKeywordSpotting
* MLPerfTinyVisualWakeWords

## PyTorch Model Delegation to Neutron Backend
First we will start with an example script converting the model. This example show the CifarNet model preparation. 
It is the same model which is part of the `example_cifarnet` in 
[MCUXpresso SDK](https://www.nxp.com/design/design-center/software/development-software/mcuxpresso-software-and-tools-/mcuxpresso-software-development-kit-sdk:MCUXpresso-SDK).

The NXP MCUXpresso software and tools offer comprehensive development solutions designed to help accelerate embedded 
system development of applications based on MCUs from NXP. The MCUXpresso SDK includes a flexible set of peripheral 
drivers designed to speed up and simplify development of embedded applications.

The steps are expected to be executed from the `executorch` root folder.

1. Run the `aot_neutron_compile.py` example with the `cifar10` model 
    ```commandline
    $ python -m examples.nxp.aot_neutron_compile --quantize \
        --delegate -m cifar10 
    ```

2. It will generate you `cifar10_nxp_delegate.pte` file which can be used with the MCUXpresso SDK `cifarnet_example` 
project, presented [here](https://mcuxpresso.nxp.com/mcuxsdk/latest/html/middleware/eiq/executorch/docs/nxp/topics/example_applications.html#how-to-build-and-run-executorch-cifarnet-example).
This project will guide you through the process of deploying your PTE model to the device.
To get the MCUXpresso SDK follow this [guide](https://mcuxpresso.nxp.com/mcuxsdk/latest/html/middleware/eiq/executorch/docs/nxp/topics/getting_mcuxpresso.html),
use the MCUXpresso SDK v26.06.00. 

## Cross-compiling the runner for i.MX95 / i.MX943

`executor_runner/cross_build_imx.sh` cross-compiles `nxp_executor_runner_<target>` for the board (AArch64 Linux):
```commandline
$ examples/nxp/executor_runner/cross_build_imx.sh --target=imx95
```
Supported targets are `imx95` and `imx943`. Requirements:
* An x86_64 Linux host with `cmake`, `make`, `tar`, `curl` and `sha256sum`.
* The `eiq_neutron_sdk` package installed for the `python` in `PATH`, in the version that includes the board library
  (`target/<target>/<target>/libNeutronDriver.a`). Install it with `pip install -r backends/nxp/requirements-eiq.txt`.

The script downloads the Arm GNU `aarch64-none-linux-gnu` toolchain, verifies its SHA-256 checksum and builds into
`cmake-out-imx` in the `executorch` root folder (override with `--tools-dir=`). The toolchain is downloaded only once.
Set `TOOLCHAIN_URL` and `TOOLCHAIN_SHA256` to use a mirror. The script prints the location of the binary at the end.

`executor_runner/run_on_imx.sh` copies the runner, a model and a dataset to the board over SSH and runs it:
```commandline
$ examples/nxp/executor_runner/run_on_imx.sh --ip=<board-ip> \
    --model=<model.pte> --dataset=<dataset-dir> --workdir=<dir-on-board>
```
`--ip`, `--model`, `--dataset` and `--workdir` are mandatory. `--user` (default `root`) and `--runner` are optional.
The board type (i.MX95 or i.MX943) is read from the board to pick the runner built by `cross_build_imx.sh`.
The output tensors and the ETDump trace are saved in the `results` folder inside the working directory on the board.
SSH key login to the board is recommended, otherwise the password is requested several times.
