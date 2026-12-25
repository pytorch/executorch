load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "get_aten_mode_options", "runtime")

def define_common_targets(is_fbcode = False):
    """Defines targets that should be shared between fbcode and xplat.

    The directory containing this targets.bzl file should also contain both
    TARGETS and BUCK files that call this function.
    """

    for aten_mode in get_aten_mode_options():
        aten_suffix = ("_aten" if aten_mode else "")

        runtime.cxx_library(
            name = "test_backend_compiler_lib" + aten_suffix,
            srcs = [
                "test_backend_compiler_lib.cpp",
            ],
            visibility = [
                "//executorch/exir/backend/test/...",
                "//executorch/runtime/backend/...",
                "//executorch/extension/pybindings/...",
                "//executorch/extension/module/test/...",
                "//executorch/devtools/fb/runners/...",
                "//executorch/test/...",
                "//executorch/examples/...",
            ],
            # registration of backends is done through a static global
            compiler_flags = ["-Wno-global-constructors"],
            preprocessor_flags = ["-DUSE_ATEN_LIB"] if aten_mode else [],
            exported_deps = [
                "//executorch/runtime/backend:interface" + aten_suffix,
            ],
            # TestBackendCompilerLib.cpp needs to compile with executor as whole
            # @lint-ignore BUCKLINT: Avoid `link_whole=True` (https://fburl.com/avoid-link-whole)
            link_whole = True,
        )

        runtime.cxx_library(
            name = "test_backend_with_delegate_mapping" + aten_suffix,
            srcs = [
                "test_backend_with_delegate_mapping.cpp",
            ],
            visibility = [
                "//executorch/exir/backend/test/...",
                "//executorch/runtime/backend/...",
                "//executorch/extension/pybindings/...",
                "//executorch/devtools/fb/runners/...",
                "//executorch/test/...",
                "//executorch/examples/...",
            ],
            # registration of backends is done through a static global
            compiler_flags = ["-Wno-global-constructors"],
            preprocessor_flags = ["-DUSE_ATEN_LIB"] if aten_mode else [],
            exported_deps = [
                "//executorch/runtime/backend:interface" + aten_suffix,
            ],
            # TestBackendCompilerLib.cpp needs to compile with executor as whole
            # @lint-ignore BUCKLINT: Avoid `link_whole=True` (https://fburl.com/avoid-link-whole)
            link_whole = True,
        )

        runtime.cxx_test(
            name = "executor_test" + aten_suffix,
            srcs = [
                "executor_test.cpp",
            ],
            deps = [
                "//executorch/extension/pytree:pytree",
                "//executorch/kernels/portable:generated_lib" + aten_suffix,
                "//executorch/runtime/core/exec_aten/testing_util:tensor_util" + aten_suffix,
                "//executorch/runtime/core/exec_aten:lib" + aten_suffix,
                "//executorch/runtime/core:evalue" + aten_suffix,
                "//executorch/runtime/kernel:kernel_runtime_context" + aten_suffix,
                "//executorch/runtime/kernel:operator_registry" + aten_suffix,
                "//executorch/runtime/platform:platform",
            ],
        )

    runtime.cxx_library(
        name = "managed_memory_manager",
        srcs = [],
        exported_headers = [
            "managed_memory_manager.h",
        ],
        visibility = ["PUBLIC"],
        deps = [
            "//executorch/runtime/core:memory_allocator",
            "//executorch/runtime/executor:memory_manager",
        ],
    )

    runtime.cxx_test(
        name = "pte_data_map_test",
        srcs = [
            "pte_data_map_test.cpp",
        ],
        deps = [
            "//executorch/extension/data_loader:file_data_loader",
            "//executorch/extension/testing_util:temp_file",
            "//executorch/runtime/executor:pte_data_map",
            "//executorch/schema:program",
        ],
    )

    runtime.cxx_test(
        name = "method_meta_factory_test",
        srcs = ["method_meta_factory_test.cpp"],
        deps = [
            "//executorch/runtime/executor:program",
            "//executorch/schema:program",
        ],
    )

    # TODO(dbort): Find a way to make these run for ANDROID/APPLE in xplat. The
    # android and ios test determinators don't like the reference to the model
    # file in fbcode. See https://fburl.com/9esapdmd
    if not runtime.is_oss and is_fbcode:
        modules_env = {
            # Deprecated model that still works with ExecuTorch runtime.
            "DEPRECATED_ET_MODULE_LINEAR_CONSTANT_BUFFER_PATH": "$(location fbcode//executorch/test/models/deprecated:ModuleLinear-no-constant-segment.pte)",
            # The tests use this var to find the program file to load. This uses
            # an fbcode target path because the authoring/export tools
            # intentionally don't work in xplat (since they're host-only tools).
            "ET_MODULE_ADD_HALF_PATH": "$(location fbcode//executorch/test/models:exported_programs[ModuleAddHalf.pte])",
            "ET_MODULE_ADD_PATH": "$(location fbcode//executorch/test/models:exported_programs[ModuleAdd.pte])",
            "ET_MODULE_CHANNELS_LAST_PATH": "$(location fbcode//executorch/test/models:exported_programs[ModuleChannelsLast.pte])",
            "ET_MODULE_DYNAMIC_CAT_UNALLOCATED_IO_PATH": "$(location fbcode//executorch/test/models:exported_programs[ModuleDynamicCatUnallocatedIO.pte])",
            "ET_MODULE_INDEX_PATH": "$(location fbcode//executorch/test/models:exported_programs[ModuleIndex.pte])",
            "ET_MODULE_ADD_MUL_PATH": "$(location fbcode//executorch/test/models:exported_programs[ModuleAddMul.pte])",
            "ET_MODULE_MULTI_ENTRY_PATH": "$(location fbcode//executorch/test/models:exported_programs[ModuleMultipleEntry.pte])",
            "ET_MODULE_SIMPLE_TRAIN_PATH": "$(location fbcode//executorch/test/models:exported_programs[ModuleSimpleTrain.pte])",
            "ET_MODULE_STATEFUL_PATH": "$(location fbcode//executorch/test/models:exported_programs[ModuleStateful.pte])",
            "ET_MODULE_ADD_MUL_PROGRAM_PATH": "$(location fbcode//executorch/test/models:exported_program_and_data[ModuleAddMul.pte])",
            "ET_MODULE_ADD_MUL_DATA_PATH": "$(location fbcode//executorch/test/models:exported_program_and_data[ModuleAddMul.ptd])",
            "ET_MODULE_LINEAR_DATA_PATH": "$(location fbcode//executorch/test/models:exported_program_and_data[ModuleLinear.ptd])",
        }

        runtime.cxx_test(
            name = "allocation_failure_stress_test",
            srcs = [
                "allocation_failure_stress_test.cpp",
            ],
            deps = [
                ":managed_memory_manager",
                "//executorch/runtime/executor:program",
                "//executorch/kernels/portable:generated_lib",
                "//executorch/extension/data_loader:file_data_loader",
                "//executorch/extension/runner_util:inputs",
            ],
            env = modules_env,
        )

        runtime.cxx_test(
            name = "merged_data_map_test",
            srcs = [
                "merged_data_map_test.cpp",
            ],
            deps = [
                "//executorch/extension/data_loader:file_data_loader",
                "//executorch/extension/flat_tensor:flat_tensor_data_map",
                "//executorch/runtime/executor:merged_data_map",
            ],
            env = modules_env,
        )

        runtime.cxx_test(
            name = "method_test",
            srcs = [
                "method_test.cpp",
            ],
            deps = [
                ":managed_memory_manager",
                "//executorch/runtime/executor:merged_data_map",
                "//executorch/runtime/executor:program",
                "//executorch/extension/data_loader:buffer_data_loader",
                "//executorch/extension/data_loader:file_data_loader",
                "//executorch/extension/flat_tensor:flat_tensor_data_map",
                "//executorch/extension/runner_util:inputs",
                "//executorch/kernels/portable:generated_lib",
                "//executorch/schema:program",
            ],
            env = modules_env,
        )

        for aten_mode in get_aten_mode_options():
            aten_suffix = ("_aten" if aten_mode else "")

            runtime.cxx_test(
                name = "method_input_layout_test" + aten_suffix,
                srcs = [
                    "method_input_layout_test.cpp",
                ],
                deps = [
                    ":managed_memory_manager",
                    "//executorch/extension/data_loader:file_data_loader",
                    "//executorch/kernels/portable:generated_lib" + aten_suffix,
                    "//executorch/runtime/core/exec_aten/testing_util:tensor_util" + aten_suffix,
                    "//executorch/runtime/executor:program" + aten_suffix,
                ],
                env = modules_env,
            )

        runtime.cxx_test(
            name = "method_tensor_data_validation_test",
            srcs = [
                "method_tensor_data_validation_test.cpp",
            ],
            deps = [
                ":managed_memory_manager",
                "//executorch/extension/data_loader:buffer_data_loader",
                "//executorch/kernels/portable:generated_lib",
                "//executorch/runtime/backend:interface",
                "//executorch/runtime/core:core",
                "//executorch/runtime/core/exec_aten:lib",
                "//executorch/runtime/core/exec_aten/util:tensor_util",
                "//executorch/runtime/executor:program",
                "//executorch/runtime/kernel:kernel_runtime_context",
                "//executorch/runtime/kernel:operator_registry",
                "//executorch/runtime/platform:platform",
                "//executorch/schema:program",
            ],
        )

        runtime.cxx_test(
            name = "method_meta_test",
            srcs = [
                "method_meta_test.cpp",
            ],
            deps = [
                "//executorch/runtime/executor:program",
                "//executorch/extension/data_loader:buffer_data_loader",
                "//executorch/extension/data_loader:file_data_loader",
                "//executorch/schema:program",
            ],
            env = dict(
                modules_env,
                **{
                    "ET_MODULE_ADD_WITH_DEVICE_PATH": "$(location fbcode//executorch/test/models:exported_program_with_device_info[ModuleAddWithDevice.pte])",
                }
            ),
        )

        runtime.cxx_test(
            name = "program_test",
            srcs = [
                "program_test.cpp",
            ],
            deps = [
                "//executorch/runtime/executor:program",
                "//executorch/extension/data_loader:buffer_data_loader",
                "//executorch/extension/data_loader:file_data_loader",
                "//executorch/schema:program",
            ],
            env = modules_env,
        )

        runtime.cxx_test(
            name = "program_validation_test",
            srcs = [
                "program_validation_test.cpp",
            ],
            deps = [
                ":managed_memory_manager",
                "//executorch/runtime/executor:program",
                "//executorch/runtime/kernel:operator_registry",
                "//executorch/extension/data_loader:buffer_data_loader",
                "//executorch/extension/data_loader:file_data_loader",
                "//executorch/schema:program",
            ],
            env = modules_env,
        )

        runtime.cxx_test(
            name = "kernel_resolution_test",
            srcs = [
                "kernel_resolution_test.cpp",
            ],
            deps = [
                ":managed_memory_manager",
                "//executorch/runtime/executor:program",
                "//executorch/runtime/kernel:operator_registry",
                "//executorch/extension/data_loader:file_data_loader",
            ],
            env = modules_env,
        )

        runtime.cxx_test(
            name = "kernel_integration_test",
            srcs = [
                "kernel_integration_test.cpp",
            ],
            deps = [
                ":managed_memory_manager",
                "//executorch/extension/data_loader:file_data_loader",
                "//executorch/extension/runner_util:inputs",
                "//executorch/runtime/core:core",
                "//executorch/runtime/executor:program",
                "//executorch/runtime/kernel:kernel_runtime_context",
                "//executorch/runtime/kernel:operator_registry",
                "//executorch/runtime/platform:platform",
            ],
            env = modules_env,
        )

        runtime.cxx_test(
            name = "backend_integration_test",
            srcs = [
                "backend_integration_test.cpp",
            ],
            deps = [
                ":managed_memory_manager",
                "//executorch/runtime/backend:interface",
                "//executorch/runtime/executor:program",
                "//executorch/extension/data_loader:buffer_data_loader",
                "//executorch/extension/data_loader:file_data_loader",
                "//executorch/extension/runner_util:inputs",
            ],
            env = {
                # The tests use these vars to find the program files to load.
                # Uses an fbcode target path because the authoring/export tools
                # intentionally don't work in xplat (since they're host-only
                # tools).
                "ET_MODULE_ADD_MUL_NOSEGMENTS_DA1024_PATH": "$(location fbcode//executorch/test/models:exported_delegated_add_mul[ModuleAddMul-nosegments-da1024.pte])",
                "ET_MODULE_ADD_MUL_NOSEGMENTS_PATH": "$(location fbcode//executorch/test/models:exported_delegated_add_mul[ModuleAddMul-nosegments.pte])",
                "ET_MODULE_ADD_MUL_DELEGATED_PATH": "$(location fbcode//executorch/test/models:exported_delegated_add_mul[ModuleAddMul.pte])",
                "ET_MODULE_ADD_MUL_DELEGATED_SCRATCH_PATH": "$(location fbcode//executorch/test/models:exported_delegated_add_mul[ModuleAddMul-scratch.pte])",
            },
        )

        runtime.cxx_test(
            name = "backend_data_separation_test",
            srcs = [
                "backend_data_separation_test.cpp",
            ],
            deps = [
                ":managed_memory_manager",
                "//executorch/runtime/executor:program",
                "//executorch/extension/data_loader:file_data_loader",
                "//executorch/exir/backend/test/demos/rpc:executor_backend",
                "//executorch/exir/backend/test/demos/rpc:executor_backend_register",
                "//executorch/extension/flat_tensor:flat_tensor_data_map",
            ],
            env = {
                # The tests use these vars to find the program files to load.
                # Uses an fbcode target path because the authoring/export tools
                # intentionally don't work in xplat (since they're host-only
                # tools).
                "ET_MODULE_LINEAR_DELEGATE_PROGRAM_PATH": "$(location fbcode//executorch/test/models:exported_executor_backend_program_and_data[ModuleLinear-e.pte])",
                "ET_MODULE_LINEAR_DATA_PATH": "$(location fbcode//executorch/test/models:exported_program_and_data[ModuleLinear.ptd])",
            },
        )
        runtime.cxx_test(
            name = "memory_manager_test",
            srcs = [
                "memory_manager_test.cpp",
            ],
            deps = [
                "//executorch/runtime/core:memory_allocator",
                "//executorch/runtime/executor:memory_manager",
            ],
        )

        runtime.cxx_test(
            name = "tensor_parser_test",
            srcs = [
                "tensor_parser_test.cpp",
            ],
            deps = [
                ":managed_memory_manager",
                "//executorch/runtime/executor:program",
                "//executorch/extension/data_loader:file_data_loader",
                "//executorch/kernels/portable:generated_lib",
                "//executorch/schema:program",
            ],
            env = modules_env,
        )

        runtime.cxx_test(
            name = "tensor_parser_aten_test",
            srcs = [
                "tensor_parser_aten_test.cpp",
            ],
            deps = [
                ":managed_memory_manager",
                "//executorch/runtime/executor:program_aten",
                "//executorch/runtime/core/exec_aten:lib_aten",
                "//executorch/schema:program",
            ],
        )

        runtime.cxx_test(
            name = "tensor_parser_device_test",
            srcs = [
                "tensor_parser_device_test.cpp",
            ],
            deps = [
                ":managed_memory_manager",
                "//executorch/runtime/executor:program",
                "//executorch/runtime/core:device_allocator",
                "//executorch/runtime/core:device_memory_buffer",
                "//executorch/runtime/core/test:mock_cuda_allocator",
                "//executorch/extension/data_loader:file_data_loader",
                "//executorch/extension/flat_tensor:flat_tensor_data_map",
                "//executorch/schema:program",
            ],
            env = {
                "ET_MODULE_ADD_WITH_DEVICE_PATH": "$(location fbcode//executorch/test/models:exported_program_with_device_info[ModuleAddWithDevice.pte])",
                "ET_MODULE_ADD_CONSTANT_WITH_DEVICE_PATH": "$(location fbcode//executorch/test/models:exported_program_with_device_info[ModuleAddConstantWithDevice.pte])",
                "ET_MODULE_ADD_CONSTANT_WITH_DEVICE_PROGRAM_PATH": "$(location fbcode//executorch/test/models:exported_program_with_device_info[ModuleAddConstantWithDeviceProgram.pte])",
                "ET_MODULE_ADD_CONSTANT_WITH_DEVICE_DATA_PATH": "$(location fbcode//executorch/test/models:exported_program_with_device_info[ModuleAddConstantWithDeviceProgram.ptd])",
            },
        )
