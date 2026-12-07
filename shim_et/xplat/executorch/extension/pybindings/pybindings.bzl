load("@fbsource//xplat/executorch/backends:backends.bzl", "get_all_cpu_backend_targets")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

# Aten ops with portable kernel
MODELS_ATEN_OPS_LEAN_MODE_GENERATED_LIB = [
    "//executorch/configurations:optimized_native_cpu_ops",
    "//executorch/kernels/quantized:generated_lib",
]

PORTABLE_MODULE_DEPS = [
    "//executorch/runtime/kernel:operator_registry",
    "//executorch/runtime/executor:program",
    "//executorch/runtime/core:device_memory_buffer",
    "//executorch/devtools/bundled_program/schema:bundled_program_schema_fbs",
    "//executorch/devtools/bundled_program:runtime",
    "//executorch/extension/data_loader:buffer_data_loader",
    "//executorch/extension/data_loader:mmap_data_loader",
    "//executorch/extension/flat_tensor:flat_tensor_data_map",
    "//executorch/extension/memory_allocator:malloc_memory_allocator",
    "//executorch/extension/module:bundled_module",
    "//executorch/extension/module:module",
    "//executorch/extension/tensor:tensor",
    "//executorch/runtime/executor/test:test_backend_compiler_lib",
    "//executorch/devtools/etdump:etdump_flatcc",
] + get_all_cpu_backend_targets()

ATEN_MODULE_DEPS = [
    "//executorch/runtime/kernel:operator_registry_aten",
    "//executorch/runtime/executor:program_aten",
    "//executorch/runtime/core:device_memory_buffer",
    "//executorch/runtime/core/exec_aten:lib_aten",
    "//executorch/devtools/bundled_program/schema:bundled_program_schema_fbs",
    "//executorch/extension/data_loader:buffer_data_loader",
    "//executorch/extension/data_loader:mmap_data_loader",
    "//executorch/extension/flat_tensor:flat_tensor_data_map_aten",
    "//executorch/extension/memory_allocator:malloc_memory_allocator",
    "//executorch/extension/module:bundled_module_aten",
    "//executorch/extension/module:module_aten",
    "//executorch/extension/tensor:tensor_aten",
    "//executorch/devtools/bundled_program:runtime_aten",
    "//executorch/runtime/executor/test:test_backend_compiler_lib_aten",
    "//executorch/devtools/etdump:etdump_flatcc",
]

# Generated lib for all ATen ops with aten kernel used by models in model inventory
MODELS_ATEN_OPS_ATEN_MODE_GENERATED_LIB = [
    "//executorch/kernels/quantized:generated_lib_aten",
    "//executorch/kernels/aten:generated_lib",
]

def executorch_pybindings(
        python_module_name,
        srcs = [],
        cppdeps = [],
        visibility = ["//executorch/..."],
        types = [],
        compiler_flags = [],
        use_aten = False,
        use_cuda = False):
    if use_cuda and runtime.is_oss:
        # OSS Buck has no CUDA toolchain or CUDA backend targets; the CMake
        # build links CUDA into portable_lib instead.
        return
    runtime.cxx_python_extension(
        # @autodeps-skip
        name = python_module_name,
        srcs = [
            "//executorch/extension/pybindings:pybindings.cpp",
        ] + srcs,
        header_namespace = "executorch/extension/pybindings",
        headers = [
            "//executorch/extension/pybindings:pybindings_cuda.h",
            "//executorch/extension/pybindings:pybindings_dlpack.h",
            "//executorch/extension/pybindings:pybindings_executorch_result.h",
        ],
        types = types,
        base_module = "executorch.extension.pybindings",
        compiler_flags = compiler_flags,
        preprocessor_flags = [
            "-DEXECUTORCH_PYTHON_MODULE_NAME={}".format(python_module_name),
        ] + (["-DUSE_ATEN_LIB"] if use_aten else []) + (["-DEXECUTORCH_PYBINDINGS_CUDA"] if use_cuda else []),
        deps = [
            "//executorch/runtime/core:core",
            "//executorch/extension/threadpool:threadpool",
            "//executorch/extension/pybindings:data_loader_types",
            "//executorch/extension/pybindings:data_loader",
        ] + cppdeps + ([
            "//executorch/extension/cuda:caller_stream",
            "//executorch/extension/cuda:cuda_allocator",
        ] if use_cuda else []),
        external_deps = [
            "pybind11",
        ] + ([("cuda", None, "cuda-lazy")] if use_cuda else []) + (["libtorch_python"] if use_aten else []),
        use_static_deps = True,
        _is_external_target = bool(visibility != ["//executorch/..."]),
        visibility = visibility,
    )
