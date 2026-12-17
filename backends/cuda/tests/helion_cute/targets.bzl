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

    # Pre-varlen Helion checkouts still check the NVFP4 decoder. The full
    # plan tests are listed at run time and run on the wheel in CUDA CI.
    python_unittest(
        name = "test_nvfp4_kv_attention_source",
        srcs = [
            "test_nvfp4_kv_attention_source.py",
        ],
        supports_static_listing = False,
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
