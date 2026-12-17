load("@fbcode_macros//build_defs:python_pytest.bzl", "python_pytest")
load("@fbcode_macros//build_defs:python_unittest.bzl", "python_unittest")
load("@fbcode_macros//build_defs:python_unittest_remote_gpu.bzl", "python_unittest_remote_gpu")
load("@fbcode_macros//build_defs/lib:re_test_utils.bzl", "re_test_utils")

def define_common_targets(is_fbcode = False):
    if not is_fbcode:
        return

    python_unittest_remote_gpu(
        name = "test_lower_helion_cute",
        srcs = [
            "test_lower_helion_cute.py",
        ],
        env = {
            "RUN_CUDA_PROGRAM": "$(location //executorch/extension/pybindings/test:run_cuda_program)",
        },
        keep_gpu_sections = True,
        # Helion's CuTe backend targets Blackwell.
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "B200",
        ),
        deps = [
            "fbsource//third-party/pypi/nvidia-cutlass-dsl:nvidia-cutlass-dsl",
            "//caffe2:torch",
            "//executorch/backends/cuda/tests:test_lower_helion_lib",
            "//helion:helion",
        ],
    )

    # ExecuTorch's copy of the NVFP4-KV attention source is Helion's (CPU only;
    # skips without a Helion that has the plan's NVFP4 mode).
    python_unittest(
        name = "test_nvfp4_kv_attention_source",
        srcs = [
            "test_nvfp4_kv_attention_source.py",
        ],
        deps = [
            "fbsource//third-party/pypi/nvidia-cutlass-dsl:nvidia-cutlass-dsl",
            "fbsource//third-party/pypi/pytest:pytest",
            "//caffe2:torch",
            "//executorch/backends/cuda:helion_bf16_kv_attention",
            "//helion:helion",
        ],
    )

    # The attention swap's tests. Every class but the SM120 one needs no GPU;
    # the SM120 class skips, as no remote-execution GPU is an SM120 part.
    # CondOperandLayoutTest loads an AOTInductor package, which needs libtorch's
    # aoti_torch_* symbols (//caffe2:libtorch) and an unpacked PAR.
    python_unittest(
        name = "test_helion_attention_swap_cpu",
        srcs = [
            "test_helion_attention_swap.py",
        ],
        package_style = "inplace",
        deps = [
            "fbsource//third-party/pypi/nvidia-cutlass-dsl:nvidia-cutlass-dsl",
            "fbsource//third-party/pypi/pytest:pytest",
            "//caffe2:libtorch",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_passes",
            "//executorch/backends/cuda:helion_attention_swap",
            "//executorch/backends/cuda:helion_bf16_kv_attention",
            "//executorch/backends/cuda:lower_helion",
            "//executorch/exir:lib",
            "//executorch/extension/llm/cache:cache",
            "//helion:helion",
        ],
    )

    # The q4_zpf16_a8 CuTe kernels' configs were tuned and tested on SM120
    # (test_helion_q4_zpf16_a8.py) and SM89 (test_helion_q4_zpf16_a8_sm89.py);
    # each module skips on other GPUs.
    python_unittest_remote_gpu(
        name = "test_helion_q4_zpf16_a8",
        srcs = [
            "test_helion_q4_zpf16_a8.py",
            "test_helion_q4_zpf16_a8_sm89.py",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "B200",
        ),
        deps = [
            "fbsource//third-party/pypi/nvidia-cutlass-dsl:nvidia-cutlass-dsl",
            "fbsource//third-party/pypi/pytest:pytest",
            "//caffe2:torch",
            "//executorch/backends/cuda:helion_q4_zpf16_a8",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/backends/cuda/tests:q4_zpf16_test_utils",
            "//executorch/backends/cuda/tests:test_q4_zpf16_a8_gate_up_lib",
            "//executorch/backends/cuda/tests:test_q4_zpf16_a8_prefill_gemm_lib",
            "//helion:helion",
        ],
        test_rule = python_pytest,
    )

    # The M-range tables' shape: runs on CPU, unlike the GPU tests above.
    python_unittest(
        name = "test_helion_q4_zpf16_a8_tables",
        srcs = [
            "test_helion_q4_zpf16_a8_tables.py",
        ],
        deps = [
            "//executorch/backends/cuda:helion_q4_zpf16_a8",
            "//helion:helion",
        ],
    )

    # Lowers each program in a process of its own; running a CUDA program is
    # skipped in fbcode.
    python_unittest_remote_gpu(
        name = "test_helion_q4_zpf16_a8_swap",
        srcs = [
            "test_helion_q4_zpf16_a8_swap.py",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "B200",
        ),
        deps = [
            "fbsource//third-party/pypi/nvidia-cutlass-dsl:nvidia-cutlass-dsl",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:helion_q4_zpf16_a8",
            "//executorch/backends/cuda:lower_helion",
            "//executorch/backends/cuda:q4_zpf16_a8_linear",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/backends/cuda/tests:q4_zpf16_test_utils",
            "//executorch/exir:lib",
            "//executorch/exir/backend:compile_spec_schema",
            "//executorch/export:export_utils",
            "//executorch/runtime:runtime",
            "//helion:helion",
        ],
    )
