load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")
load("@fbcode_macros//build_defs:python_pytest.bzl", "python_pytest")
load("@fbcode_macros//build_defs:python_unittest.bzl", "python_unittest")
load("@fbcode_macros//build_defs:python_unittest_remote_gpu.bzl", "python_unittest_remote_gpu")
load("@fbcode_macros//build_defs/lib:re_test_utils.bzl", "re_test_utils")

def define_common_targets(is_fbcode = False):
    if not is_fbcode:
        return

    python_unittest(
        name = "test_cpu_count",
        srcs = [
            "test_cpu_count.py",
        ],
        deps = [
            "//executorch/backends/cuda:cpu_count",
        ],
    )

    python_unittest_remote_gpu(
        name = "test_topk_order",
        srcs = ["test_topk_order.py"],
        keep_gpu_sections = True,
        package_style = "inplace",
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
        ],
    )

    python_unittest_remote_gpu(
        name = "test_topk",
        srcs = ["test_topk.py"],
        labels = ["extended"],
        env = {
            "EXECUTORCH_EXECUTOR_RUNNER": "$(location //executorch/examples/portable/executor_runner:cuda_executor_runner)",
        },
        keep_gpu_sections = True,
        package_style = "inplace",
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/exir/passes:lib",
            "fbsource//third-party/pypi/numpy:numpy",
        ],
    )

    python_unittest_remote_gpu(
        name = "test_cuda_export",
        srcs = [
            "test_cuda_export.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":routing_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:triton_replacement_pass",
            "//executorch/exir:lib",
            "//executorch/exir/backend:backend_api",
            "//executorch/exir/backend:compile_spec_schema",
            "//executorch/examples/models/toy_model:toy_model",
            "//executorch/export:export_utils",
            "//executorch/runtime:runtime",
            "fbsource//third-party/pypi/numpy:numpy",
        ],
        env = {
            "RUN_CUDA_PROGRAM": "$(location //executorch/extension/pybindings/test:run_cuda_program)",
        },
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_measured_routing",
        srcs = [
            "test_measured_routing.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:triton_measured_routing",
            "//executorch/backends/cuda:triton_replacement_pass",
            "//executorch/backends/cuda:triton_routing",
            "//executorch/exir:lib",
            "//executorch/exir/backend:compile_spec_schema",
            "//executorch/exir/dialects:lib",
            "//executorch/export:export_utils",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_triton_replacement",
        srcs = [
            "test_triton_replacement.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_replacement_pass",
            "//executorch/backends/cuda:triton_routing",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_conv_binding",
        srcs = [
            "test_conv_binding.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir/dialects:lib",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_conv_routing",
        srcs = [
            "test_conv_routing.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":routing_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/backends/cuda:triton_measured_routing",
            "//executorch/backends/cuda:triton_replacement_pass",
            "//executorch/exir:lib",
            "//executorch/exir/backend:backend_details",
            "//executorch/exir/backend:compile_spec_schema",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_gemm_routing",
        srcs = [
            "test_gemm_routing.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":routing_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/backends/cuda:triton_measured_routing",
            "//executorch/backends/cuda:triton_replacement_pass",
            "//executorch/backends/cuda:triton_routing",
            "//executorch/exir:lib",
            "//executorch/exir/backend:compile_spec_schema",
            "//executorch/exir/dialects:lib",
            "//executorch/export:export_utils",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_gemm_linear",
        srcs = [
            "test_gemm_linear.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":routing_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/export:export_utils",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_conv_depthwise",
        srcs = [
            "test_conv_depthwise.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":routing_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/export:export_utils",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_conv_implicit_gemm",
        env = {"EXECUTORCH_CUDA_EXHAUSTIVE_TESTS": "1"},
        srcs = [
            "test_conv_implicit_gemm.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":routing_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/export:export_utils",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_lower_helion",
        srcs = [
            "test_lower_helion.py",
        ],
        env = {
            "RUN_CUDA_PROGRAM": "$(location //executorch/extension/pybindings/test:run_cuda_program)",
        },
        deps = [
            "fbsource//third-party/pypi/numpy:numpy",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:lower_helion",
            "//executorch/exir:lib",
            "//helion:helion",
        ],
        keep_gpu_sections = True,
        visibility = ["//executorch/..."],
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    # The q4_zpf16_a8 op tests' checks, for the Helion kernels' tests.
    runtime.python_library(
        name = "test_q4_zpf16_a8_gate_up_lib",
        srcs = [
            "test_q4_zpf16_a8_gate_up.py",
        ],
        visibility = [
            "//executorch/backends/cuda/tests/...",
        ],
        deps = [
            ":q4_zpf16_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
    )

    runtime.python_library(
        name = "test_q4_zpf16_a8_prefill_gemm_lib",
        srcs = [
            "test_q4_zpf16_a8_prefill_gemm.py",
        ],
        visibility = [
            "//executorch/backends/cuda/tests/...",
        ],
        deps = [
            ":q4_zpf16_test_utils",
            ":triton_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/export:export_utils",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
    )

    # The same tests for Helion's CuTe backend run from helion_cute/, whose
    # PACKAGE pins the CuTe DSL version.
    runtime.python_library(
        name = "test_lower_helion_lib",
        srcs = [
            "test_lower_helion.py",
        ],
        visibility = [
            "//executorch/backends/cuda/tests/helion_cute/...",
        ],
        deps = [
            "fbsource//third-party/pypi/numpy:numpy",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:lower_helion",
            "//executorch/exir:lib",
            "//helion:helion",
        ],
    )

    runtime.python_library(
        name = "routing_test_utils",
        srcs = [
            "routing_test_utils.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/exir:lib",
            "//executorch/exir/backend:backend_details",
            "//executorch/exir/backend:compile_spec_schema",
        ],
    )

    runtime.python_library(
        name = "autotune_test_utils",
        srcs = [
            "autotune_test_utils.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:cpu_count",
        ],
    )

    # The bounded off-graph KV autotune storage on torch.cond branch inputs, over
    # hand-built Inductor graphs (CPU only).
    python_unittest(
        name = "test_offgraph_kv_branch_storage",
        srcs = [
            "test_offgraph_kv_branch_storage.py",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:triton_kernels",
        ],
    )

    python_unittest_remote_gpu(
        name = "test_autotune_inputs",
        srcs = [
            "test_autotune_inputs.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_autotune_launch_params",
        srcs = [
            "test_autotune_launch_params.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/exir:lib",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_cuda_graph_timing",
        srcs = [
            "test_cuda_graph_timing.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":autotune_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/exir:lib",
            "//executorch/exir/backend:compile_spec_schema",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
            resource_units = 1,
        ),
    )

    python_unittest_remote_gpu(
        name = "test_triton_sdpa_splitk",
        env = {"EXECUTORCH_CUDA_EXHAUSTIVE_TESTS": "1"},
        srcs = [
            "test_triton_sdpa_splitk.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_sdpa_key_ranges",
        srcs = [
            "test_sdpa_key_ranges.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/export:export_utils",
            "//executorch/runtime:runtime",
            "fbsource//third-party/pypi/numpy:numpy",
        ],
        env = {
            "RUN_CUDA_PROGRAM": "$(location //executorch/extension/pybindings/test:run_cuda_program)",
        },
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_sdpa_varlen",
        srcs = [
            "test_sdpa_varlen.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":triton_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/examples/models/muse-glimmer/model:dflash_model",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100-exclusive",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_q4_gs32_zpf16_kv",
        srcs = [
            "test_q4_gs32_zpf16_kv.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":offgraph_kv_test_utils",
            ":q4_zpf16_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_int4_large_quantized_gemm",
        srcs = [
            "test_int4_large_quantized_gemm.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:coalesced_int4_tensor",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/extension/llm/export:int4",
            "//executorch/extension/llm/export:quant",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_int4_quantized_gemm",
        srcs = [
            "test_int4_quantized_gemm.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":autotune_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:coalesced_int4_tensor",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/extension/llm/export:int4",
            "//executorch/extension/llm/export:quant",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_int5_quantized_gemm",
        srcs = [
            "test_int5_dispatch.py",
            "test_int5_large_quantized_gemm.py",
            "test_int5_quantized_gemm.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:dp4a_planar_int5_tensor",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/extension/llm/export:gguf",
            "//pytorch/ao:torchao",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_int6_quantized_gemm",
        srcs = [
            "test_int6_dispatch.py",
            "test_int6_large_quantized_gemm.py",
            "test_int6_quantized_gemm.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:dp4a_planar_int6_tensor",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/extension/llm/export:gguf",
            "//pytorch/ao:torchao",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_int8_quantized_gemm",
        srcs = [
            "test_int8_dispatch.py",
            "test_int8_quantized_gemm.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "//pytorch/ao:torchao",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    runtime.python_library(
        name = "q4_zpf16_test_utils",
        srcs = [
            "q4_zpf16_test_utils.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
        ],
    )

    runtime.python_library(
        name = "triton_test_utils",
        srcs = [
            "triton_test_utils.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
        ],
    )

    python_unittest_remote_gpu(
        name = "test_int8_act_quant",
        srcs = [
            "test_int8_act_quant.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":q4_zpf16_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/export:export_utils",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_q4_zpf16_embedding",
        srcs = [
            "test_q4_zpf16_embedding.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":q4_zpf16_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/extension/llm/export:int4",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_q4_zpf16_a8_gate_up",
        env = {"EXECUTORCH_CUDA_EXHAUSTIVE_TESTS": "1"},
        srcs = [
            "test_q4_zpf16_a8_gate_up.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":q4_zpf16_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_q4_zpf16_a8_prefill_gemm",
        env = {"EXECUTORCH_CUDA_EXHAUSTIVE_TESTS": "1"},
        srcs = [
            "test_q4_zpf16_a8_prefill_gemm.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":q4_zpf16_test_utils",
            ":triton_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/export:export_utils",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_q4_zpf16_a8_small_m_gemm",
        env = {"EXECUTORCH_CUDA_EXHAUSTIVE_TESTS": "1"},
        srcs = [
            "test_q4_zpf16_a8_small_m_gemm.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":q4_zpf16_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_q4_zpf16_a8_gemv",
        env = {"EXECUTORCH_CUDA_EXHAUSTIVE_TESTS": "1"},
        srcs = [
            "test_q4_zpf16_a8_gemv.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":q4_zpf16_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_q4_zpf16_a8_linear",
        srcs = [
            "test_q4_zpf16_a8_linear.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":q4_zpf16_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:q4_zpf16_a8_linear",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/export:export_utils",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_offgraph_kv",
        srcs = [
            "test_offgraph_kv.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":offgraph_kv_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:cuda_passes",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/exir/backend:compile_spec_schema",
            "//executorch/exir/dialects:lib",
            # The oracle is the neutral op itself, not a reference rebuilt here.
            "//executorch/extension/llm/cache:cache",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_offgraph_kv_nvfp4",
        srcs = [
            "test_offgraph_kv_nvfp4.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":nvfp4_test_utils",
            ":offgraph_kv_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:cuda_passes",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/exir/backend:compile_spec_schema",
            "//executorch/exir/dialects:lib",
            # The oracle is the neutral op itself, not a reference rebuilt here.
            "//executorch/extension/llm/cache:cache",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_offgraph_kv_batched_sequence",
        srcs = [
            "test_offgraph_kv_batched_sequence.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":offgraph_kv_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:cuda_passes",
            "//executorch/exir:lib",
            "//executorch/exir/backend:compile_spec_schema",
            "//executorch/exir/dialects:lib",
            "//executorch/examples/models/muse-glimmer/model:dflash_model",
            # The oracle is the neutral op itself, not a reference rebuilt here.
            "//executorch/extension/llm/cache:cache",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100-exclusive",
        ),
    )

    runtime.python_library(
        name = "offgraph_kv_test_utils",
        srcs = [
            "offgraph_kv_test_utils.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "fbsource//third-party/pypi/packaging:packaging",
        ],
    )

    python_unittest_remote_gpu(
        name = "test_offgraph_kv_q4_gs32_zpf16",
        srcs = [
            "test_offgraph_kv_q4_gs32_zpf16.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":offgraph_kv_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:cuda_passes",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/exir/backend:compile_spec_schema",
            # The oracle is the neutral op itself, not a reference rebuilt here.
            "//executorch/extension/llm/cache:cache",
            "//executorch/extension/llm/export:model_metadata",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest(
        name = "test_quantized_gemm_family",
        srcs = [
            "test_quantized_gemm_family.py",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
        ],
    )

    python_unittest(
        name = "test_gemm_family_dispatch",
        srcs = [
            "test_gemm_family_dispatch.py",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
        ],
    )

    python_unittest_remote_gpu(
        name = "test_triton_mutation_cache",
        srcs = [
            "test_triton_mutation_cache.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest_remote_gpu(
        name = "test_cuda_weight_reuse",
        srcs = [
            "test_cuda_weight_reuse.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/aoti:aoti_backend",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/exir:lib",
            "//executorch/exir/passes:remove_mixed_type_operators",
            "//executorch/exir/passes:scalar_to_tensor_pass",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
    )

    python_unittest(
        name = "test_cuda_partitioner",
        srcs = [
            "test_cuda_partitioner.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/exir:lib",
            "//executorch/exir/backend:compile_spec_schema",
        ],
    )

    python_unittest(
        name = "test_remap_pte_devices",
        srcs = [
            "test_remap_pte_devices.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:remap_pte_devices",
            "//executorch/backends/cuda:scripts_atomic_output",
            "//executorch/exir:lib",
            "//executorch/exir:scalar_type",
            "//executorch/exir/_serialize:lib",
            "//executorch/exir:schema",
            "//executorch/exir/backend:compile_spec_schema",
            "//executorch/exir/backend/test:device_util",
        ],
    )

    runtime.python_library(
        name = "nvfp4_test_utils",
        srcs = ["nvfp4_test_utils.py"],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:nvfp4_tensor",
            "//executorch/extension/llm/export:nvfp4",
        ],
    )

    runtime.python_library(
        name = "nvfp4_gemma_test_utils",
        srcs = ["nvfp4_gemma_test_utils.py"],
        deps = [
            "//caffe2:torch",
            "//executorch/examples/models/gemma4_31b:quant",
            "//executorch/extension/llm/export:nvfp4",
        ],
    )

    python_pytest(
        name = "test_nvfp4_tensor",
        srcs = ["test_nvfp4_tensor.py"],
        deps = ["//caffe2:torch", "//executorch/backends/cuda:cuda_backend", "//executorch/backends/cuda:nvfp4_tensor", "//executorch/export:export_utils", "//executorch/extension/llm/export:nvfp4", "//pytorch/ao:torchao", "fbsource//third-party/pypi/pytest:pytest", ":nvfp4_test_utils"],
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_kernels",
        srcs = ["test_nvfp4_kernels.py", "test_nvfp4_act_spec.py"],
        deps = ["//caffe2:torch", "//executorch/backends/cuda:autotune", "//executorch/backends/cuda:nvfp4_tensor", "//executorch/extension/llm/export:nvfp4", "fbsource//third-party/pypi/pytest:pytest", "//executorch/backends/cuda:triton_kernels", ":nvfp4_test_utils", "//executorch/backends/cuda:quantize_op_dispatch"],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(platform = "gpu-remote-execution", subplatform = "A100"),
        test_rule = python_pytest,
    )

    python_pytest(
        name = "test_nvfp4_packers",
        srcs = ["test_nvfp4_packers.py"],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:nvfp4_tensor",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/examples/models/gemma4_31b:quant",
            "//executorch/extension/llm/export:nvfp4",
            "fbsource//third-party/pypi/pytest:pytest",
            ":nvfp4_gemma_test_utils",
            ":nvfp4_test_utils",
        ],
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_dispatch",
        srcs = ["test_nvfp4_fusion.py", "test_nvfp4_unit_scale.py", "test_nvfp4_export.py", "test_nvfp4_fixed_prefill.py", "test_nvfp4_split_k_export.py", "test_nvfp4_gate_up.py"],
        deps = ["//caffe2:torch", "//executorch/backends/cuda:autotune", "//executorch/backends/cuda:nvfp4_tensor", "//executorch/extension/llm/export:nvfp4", "fbsource//third-party/pypi/pytest:pytest", "//executorch/backends/cuda:triton_kernels", ":nvfp4_test_utils", "//executorch/backends/cuda:quantize_op_dispatch", "//executorch/backends/cuda:cuda_backend", "//executorch/backends/cuda:cuda_partitioner", "//executorch/exir:lib", "//executorch/export:export_utils", "//executorch/runtime:runtime", ":nvfp4_gemma_test_utils"],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(platform = "gpu-remote-execution", subplatform = "A100"),
        test_rule = python_pytest,
    )

    python_pytest(
        name = "test_nvfp4_act_policy",
        srcs = ["test_nvfp4_act_policy.py"],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:nvfp4_tensor",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
            ":nvfp4_test_utils",
        ],
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_act_numerics",
        srcs = ["test_nvfp4_act_numerics.py", "test_nvfp4_static_act.py"],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:nvfp4_tensor",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/export:export_utils",
            "//executorch/runtime:runtime",
            "fbsource//third-party/pypi/pytest:pytest",
            ":nvfp4_test_utils",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(platform = "gpu-remote-execution", subplatform = "A100"),
        test_rule = python_pytest,
    )

    python_pytest(
        name = "test_nvfp4_launch_validation_cpu",
        srcs = ["test_nvfp4_launch_validation.py"],
        pytest_expr = ["not (partial_offsets_and_masks or graph_capture)"],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
            ":nvfp4_test_utils",
        ],
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_launch_validation",
        srcs = ["test_nvfp4_launch_validation.py"],
        pytest_expr = ["partial_offsets_and_masks or graph_capture"],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
            ":nvfp4_test_utils",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(platform = "gpu-remote-execution", subplatform = "A100"),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_soft_decode",
        env = {"EXECUTORCH_CUDA_EXHAUSTIVE_TESTS": "1"},
        srcs = [
            "test_nvfp4_soft_decode.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":nvfp4_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_small_m_gemm",
        srcs = [
            "test_nvfp4_small_m_gemm.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":nvfp4_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:autotune",
            "//executorch/backends/cuda:nvfp4_tensor",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_spec_routes",
        srcs = [
            "test_nvfp4_spec_routes.py",
        ],
        deps = [
            ":nvfp4_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:nvfp4_tensor",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_kv_cache",
        srcs = [
            "test_nvfp4_kv_cache.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            ":nvfp4_test_utils",
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:cuda_passes",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/export:export_utils",
            "//executorch/runtime:runtime",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_kv_bitexact",
        srcs = [
            "test_nvfp4_kv_bitexact.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_attn_act",
        srcs = [
            "test_nvfp4_attn_act.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:nvfp4_tensor",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "fbsource//third-party/pypi/pytest:pytest",
            ":nvfp4_test_utils",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_mxfp8",
        srcs = [
            "test_nvfp4_mxfp8.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:nvfp4_tensor",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/export:export_utils",
            "//executorch/runtime:runtime",
            "fbsource//third-party/pypi/pytest:pytest",
            ":nvfp4_test_utils",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )

    python_unittest_remote_gpu(
        name = "test_nvfp4_mxfp8_prefill",
        srcs = [
            "test_nvfp4_mxfp8_prefill.py",
        ],
        visibility = [
            "//executorch/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/cuda:cuda_backend",
            "//executorch/backends/cuda:cuda_partitioner",
            "//executorch/backends/cuda:nvfp4_tensor",
            "//executorch/backends/cuda:quantize_op_dispatch",
            "//executorch/backends/cuda:triton_kernels",
            "//executorch/exir:lib",
            "//executorch/export:export_utils",
            "//executorch/runtime:runtime",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
        keep_gpu_sections = True,
        remote_execution = re_test_utils.remote_execution(
            platform = "gpu-remote-execution",
            subplatform = "A100",
        ),
        test_rule = python_pytest,
    )
