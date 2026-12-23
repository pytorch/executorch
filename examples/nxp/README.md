# ExecuTorch Neutron Backend examples
This directory contains examples demonstrating the use of ExecuTorch AoT flow to convert a PyTorch model to ExecuTorch
format and delegate the model computation to eIQ Neutron NPU using the eIQ Neutron Backend.

## Layout
* `executor_runner` - contains utility to run compiled ExecuTorch programs on Neutron Backend.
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

## `aot_neutron_compile.py` options
Run `python -m examples.nxp.aot_neutron_compile --help` for the full list. The options are grouped as follows.

### Model and data
| Option | Default | Description |
|---|---|---|
| `-m`, `--model_name` | (required) | Model to compile. NXP example models: `cifar10`, `mobilenetv2`, `mlperf_tiny_anomaly_detection`, `mlperf_tiny_image_classification`, `mlperf_tiny_keyword_spotting`, `mlperf_tiny_visual_wake_words`. Other names are taken from `examples/models/`. |
| `-dst`, `--dataset_path` | `None` | Path to a custom dataset archive (`.pt`, `.xz`) used for calibration. |
| `--use_random_dataset` | `False` | Generate the calibration and testing datasets randomly instead of loading or downloading them. Requires `--num_random_samples`. |
| `--num_random_samples` | `None` | Number of random samples to generate. Only valid together with `--use_random_dataset`. |
| `--use_channels_last_dim_order` | `False` | Use the channels last dim order in the model and the Neutron backend. Only 4D inputs are converted, other inputs keep their dim order. See [nxp-dim-order.md](../../docs/source/backends/nxp/nxp-dim-order.md). |

The MLPerf Tiny and MobileNetV2 models require either `--dataset_path` or `--use_random_dataset`. The `cifar10` model
downloads the CIFAR-10 dataset from torchvision if neither is provided.

### Quantization
| Option | Default | Description |
|---|---|---|
| `-q`, `--quantize` | `False` | Produce a quantized model. Post-training quantization is used unless `--use_qat` is set. |
| `--use_qat` | `False` | Use Quantization Aware Training instead of post-training quantization. Requires `--quantize`. |
| `--qat_num_epochs` | `2` | Number of QAT training epochs, used with `--use_qat`. |
| `--calibration_batch_size` | `64` | Batch size of the calibration data used for post-training quantization. |

### Lowering
| Option | Default | Description |
|---|---|---|
| `-d`, `--delegate` | `False` | Delegate the supported parts of the model to the eIQ Neutron NPU. |
| `--target` | `imxrt700` | Platform for running the delegated model. |
| `--operators_not_to_delegate` | `[]` | Operators not to delegate, e.g. `--operators_not_to_delegate aten::convolution aten::mm`. |
| `-r`, `--remove-quant-io-ops` | `False` | Remove the I/O (de)quantize nodes. The model then accepts quantized inputs and produces quantized outputs. |
| `--fetch_constants_to_sram` | `False` | Offload the model to an external memory, allowing models which do not fit into SRAM. |
| `--dump_kernel_selection_code` | `False` | Dump a kernel selection file used to reduce the Neutron Firmware size. See [nxp-kernel-selection.md](../../docs/source/backends/nxp/nxp-kernel-selection.md). |
| `--use_sequencer` | `False` | Compile the delegated model in sequencer mode (Neutron-C only). It can reduce the runtime dispatch overhead at the cost of a larger model. See [nxp-sequencer.md](../../docs/source/backends/nxp/nxp-sequencer.md). |
| `-s`, `--so_library` | `None` | Path to a custom kernel library. |

### Testing, profiling and debugging
| Option | Default | Description |
|---|---|---|
| `-t`, `--test` | `False` | Evaluate the (quantized) model and print the accuracy. Currently supported only for `cifar10`. |
| `--use_profiling` | `False` | Create a profilable delegated model and its `ETRecord`. See [nxp-profiling.md](../../docs/source/backends/nxp/nxp-profiling.md). |
| `--etrecord_dir` | `etrecord` | Directory where the `ETRecord` is stored, used with `--use_profiling`. |
| `--visualize` | `None` | `show` opens the lowered program visualization in a browser, `store` saves it to a json file. |
| `--debug` | `False` | Set the logging level to debug. |

The output is stored as `<model_name>[_nxp_delegate][_profile].pte` in the working directory. With `--use_profiling`,
the `ETRecord` is stored as `<etrecord_dir>/<model_name>_etrecord.bin`.

Unsupported combinations of options are rejected before the model is exported, e.g. `--use_qat` with a model which does
not provide a training function, or `--test` with a model which does not provide an evaluation function.

## Usage examples
The commands are expected to be executed from the `executorch` root folder.

* Quantize the model with QAT running 5 training epochs:
    ```commandline
    $ python -m examples.nxp.aot_neutron_compile --quantize --use_qat --qat_num_epochs 5 \
        --delegate -m mlperf_tiny_image_classification --dataset_path <path_to_dataset>
    ```

* Quantize the model using a randomly generated calibration dataset, without downloading any data:
    ```commandline
    $ python -m examples.nxp.aot_neutron_compile --quantize \
        --delegate -m mlperf_tiny_keyword_spotting \
        --use_random_dataset --num_random_samples 10
    ```

* Quantize the CifarNet model and print its accuracy on the CIFAR-10 testing dataset:
    ```commandline
    $ python -m examples.nxp.aot_neutron_compile --quantize --test \
        --delegate -m cifar10
    ```
