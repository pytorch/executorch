# Direct Mode

## Introduction
This tutorial will cover **Direct Mode**, also known as the **Native DSP Backend** in the QNN SDK. The QNN SDK provides predefined protocols for general use cases. However, there may be situations where users want to go further and define their own RPC calls for customized workflows. For example, a user might want to reduce the number of RPC calls by combining model loading, input setting, execution, and output retrieval into fewer round trips. This approach can also improve performance by giving users control over where resources are loaded. To address this need, **Direct Mode** was introduced, providing flexibility for users to define their own FastRPC protocol. For more information about FastRPC, please refer to the [Hexagon SDK](https://www.qualcomm.com/developer/software/hexagon-npu-sdk) for details on setup, building, and defining custom protocols.

## Requirements
Below are the required files to enable **Direct Mode**. Example files are also provided for reference.
1. A **.idl** file that defines the interface. A sample self-defined protocol can be found under [qnn_executorch.idl](qnn_executorch.idl).
This file specifies how the AP and DSP communicate. It can be compiled into header, stub, and skel files using the Hexagon SDK's **qaic** compiler. More information related to **qaic** compiler can be found under `$HEXAGON_SDK_ROOT/ipc/fastrpc/qaic/Ubuntu`.

2. Implementation for the skel. An example for skel implementation [qnn_executorch.idl](qnn_executorch.idl) can be found in [qnn_executorch_imp.cpp](qnn_executorch_imp.cpp).

3. Implementation to control session and perform RPC calls. An example runner can be found in [qnn_executor_direct_runner.cpp](../../../../../examples/qualcomm/direct_executor_runner/qnn_executor_direct_runner.cpp).

## Instructions
Below are the steps to build **Direct Mode** artifacts and execute with **Direct Mode**.

1. Export required environment variables. Please export the following 2 variables:
 - `HEXAGON_SDK_ROOT`: Path to Hexagon SDK root directory.
 - `HEXAGON_TOOLS_ROOT`: Hexagon SDK includes 1 or more toolchains. If you are unsure which toolchain to use, you can check `$QNN_SDK_ROOT/share/QNN/OpPackageGenerator/makefiles/HTP/Makefile`. Inside, you will find a mapping between devices and toolchains. The path to `HEXAGON_TOOLS_ROOT` should look similar to `$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.04`

2. Build necessary artifacts.
   The build differs depending on the target backend. cDSP (HTP) is relatively simple since signing is not required. On the other hand, aDSP (LPAI) requires all libraries running on aDSP to be signed. The build script handles all of this automatically. For example, if a user has an SM8850 device:

   To build for cDSP:
   ```bash
   backends/qualcomm/scripts/build.sh --build_direct_mode 3 --soc_model SM8850
   ```
   To build for aDSP:
   ```bash
   backends/qualcomm/scripts/build.sh --build_direct_mode 0 --soc_model SM8850
   ```

3. Execution.
    Below is an example to execute a unit test with direct mode using `qnn_executor_direct_runner`.
    Replace `$BACKEND` with either `htp` or `lpai`, make sure this is aligned with backend chosen during step 2:
    ```
    python backends/qualcomm/tests/test_qnn_delegate.py -k TestQNNQuantizedOperator.test_qnn_backend_adaptive_avg_pool2d --soc_model SM8850  --device $DEVICE_ID --build_folder build-android --direct_build_folder build-direct/ --backend $BACKEND
    ```

### Note
The model execution time for `qnn_executor_direct_runner` is expected to be faster than `qnn_executor_runner` because it reduces DMA usage and minimizes the number of RPC calls.
However, you may observe that the total completion time for `qnn_executor_direct_runner` appears longer. This is expected in the demo script, since the runner performs file loading and saving on the DSP side. These operations can be slightly slower compared to when the AP handles them.
In production scenarios, this difference should not be a concern. Typically, inputs will be accessed directly from memory and outputs will be handled in more optimized ways. The file I/O in the demo is included only to align the behavior of `qnn_executor_direct_runner` with `qnn_executor_runner`, and to simplify testing. It is not representative of the intended performance characteristics in real-world usage.

## aDSP TCM Memory Allocation

**Experimental APIs:** `AllocateLpaiBuffer`, `FreeLpaiBuffer`, the process-wide `QNN_RUNTIME_LPAI_MEM_TYPE` option, and the `load_with_lpai_mem_type` IDL call are experimental. These interfaces will change to use an allocator supplied by the application and per-session configuration.

By default, all memory buffers — context binary, graph scratch/persistent memory, and IO tensors — are allocated in DDR. On aDSP Direct Mode, TCM memory allocation can be enabled as an alternative to DDR.

The memory type is configured via the process-wide `QNN_RUNTIME_LPAI_MEM_TYPE` runtime backend option in the skel implementation. The `load_with_lpai_mem_type` IDL call in the example [qnn_executorch.idl](qnn_executorch.idl) shows how this option is set. For an example of integrating this with an application, see how `qnn_executor_direct_runner` sets this option through its `--lpai_mem_type` flag.

Responsibility for allocating/freeing the TCM memory is split:
- **IO tensors**: Users are responsible for allocating and freeing the input/output tensor buffers themselves. Our example skel implementation ([qnn_executorch.idl](qnn_executorch.idl)) handles this on your behalf (see `allocate_tensor_buffer`/`free_tensor_buffer` in [QnnExecuTorchIdlWrapper.cpp](QnnExecuTorchIdlWrapper.cpp)). If you define your own `.idl` file and skel instead, you are responsible for ensuring TCM memory is correctly allocated and freed, using the exported APIs below.
- **Context binary and graph scratch/persistent memory**: These are implicitly allocated and freed inside `libqnn_executorch_backend.so`; users do not need to manage this memory themselves.

### Exported memory utils APIs (experimental)
If you manage IO tensor memory yourself (e.g. with a custom skel implementation), you can perform aDSP buffer memory management using the exported functions from `libqnn_executorch_backend.so`, declared in `backends/qualcomm/runtime/backends/lpai/LpaiMemManager.h`:

- `AllocateLpaiBuffer`: Allocates a buffer of at least `size` bytes from the given memory type, padded to satisfy the backend-reported alignment requirements. Returns `nullptr` on failure.
- `FreeLpaiBuffer`: Frees a buffer previously returned by `AllocateLpaiBuffer` for the same memory type.
