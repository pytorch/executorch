# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# This file contains util functions to generate code for kernel registration for
# both AOT and runtime.

# Selective build. See codegen/tools/gen_oplist.py for how to use these
# arguments.
include(${EXECUTORCH_ROOT}/tools/cmake/Utils.cmake)

function(gen_selected_ops)
  set(arg_names LIB_NAME OPS_SCHEMA_YAML ROOT_OPS INCLUDE_ALL_OPS
                OPS_FROM_MODEL DTYPE_SELECTIVE_BUILD
  )
  cmake_parse_arguments(GEN "" "" "${arg_names}" ${ARGN})

  message(STATUS "Generating selected operator lib:")
  message(STATUS "  LIB_NAME: ${GEN_LIB_NAME}")
  message(STATUS "  OPS_SCHEMA_YAML: ${GEN_OPS_SCHEMA_YAML}")
  message(STATUS "  ROOT_OPS: ${GEN_ROOT_OPS}")
  message(STATUS "  INCLUDE_ALL_OPS: ${GEN_INCLUDE_ALL_OPS}")
  message(STATUS "  OPS_FROM_MODEL: ${GEN_OPS_FROM_MODEL}")
  message(STATUS "  DTYPE_SELECTIVE_BUILD: ${GEN_DTYPE_SELECTIVE_BUILD}")

  set(_out_dir ${CMAKE_CURRENT_BINARY_DIR}/${GEN_LIB_NAME})

  if(GEN_DTYPE_SELECTIVE_BUILD)
    if(NOT GEN_OPS_FROM_MODEL)
      message(
        FATAL_ERROR
          "  DTYPE_SELECTIVE_BUILD is only support with model API, please pass in a model"
      )
    endif()
  endif()

  set(_oplist_yaml ${_out_dir}/selected_operators.yaml)

  file(MAKE_DIRECTORY ${_out_dir})

  file(GLOB_RECURSE _codegen_tools_srcs "${EXECUTORCH_ROOT}/codegen/tools/*.py")

  set(_gen_oplist_command "${PYTHON_EXECUTABLE}" -m codegen.tools.gen_oplist
                          --output_path=${_oplist_yaml}
  )

  if(GEN_OPS_SCHEMA_YAML)
    list(APPEND _gen_oplist_command
         --ops_schema_yaml_path="${GEN_OPS_SCHEMA_YAML}"
    )
  endif()
  if(GEN_ROOT_OPS)
    list(APPEND _gen_oplist_command --root_ops="${GEN_ROOT_OPS}")
  endif()
  if(GEN_INCLUDE_ALL_OPS)
    list(APPEND _gen_oplist_command --include_all_operators)
  endif()
  list(LENGTH GEN_OPS_FROM_MODEL _model_count)
  set(_model_oplists "")
  set(_model_list "")
  if(_model_count GREATER 1)
    foreach(_model IN LISTS GEN_OPS_FROM_MODEL)
      list(LENGTH _model_oplists _model_index)
      gen_selected_ops(
        LIB_NAME
        "${GEN_LIB_NAME}/model_${_model_index}"
        OPS_FROM_MODEL
        "${_model}"
        OPS_SCHEMA_YAML
        "${GEN_OPS_SCHEMA_YAML}"
        ROOT_OPS
        "${GEN_ROOT_OPS}"
        INCLUDE_ALL_OPS
        "${GEN_INCLUDE_ALL_OPS}"
      )
      list(APPEND _model_oplists "${gen_selected_ops_output_yaml}")
    endforeach()
    set(_model_list "${_out_dir}/model_oplists.txt")
    list(JOIN _model_oplists "\n" _model_paths)
    file(
      GENERATE
      OUTPUT "${_model_list}"
      CONTENT "${_model_paths}\n"
    )
    set(_gen_oplist_command
        "${PYTHON_EXECUTABLE}" -m codegen.tools.gen_all_oplist
        --output_dir=${_out_dir} --model_file_list_path=@${_model_list}
    )
  elseif(GEN_OPS_FROM_MODEL)
    list(APPEND _gen_oplist_command --model_file_path="${GEN_OPS_FROM_MODEL}")
  endif()

  message("Command - ${_gen_oplist_command}")
  add_custom_command(
    COMMENT "Generating selected_operators.yaml for ${GEN_LIB_NAME}"
    OUTPUT ${_oplist_yaml}
    COMMAND ${_gen_oplist_command}
    DEPENDS ${GEN_OPS_SCHEMA_YAML} ${GEN_OPS_FROM_MODEL} ${_model_oplists}
            ${_model_list} ${_codegen_tools_srcs}
    WORKING_DIRECTORY ${EXECUTORCH_ROOT}
  )

  if(GEN_DTYPE_SELECTIVE_BUILD)
    set(_opvariant_h ${_out_dir}/selected_op_variants.h)
    set(_gen_opvariant_command
        "${PYTHON_EXECUTABLE}" -m codegen.tools.gen_selected_op_variants
        --yaml-file=${_oplist_yaml} --output-dir=${_out_dir}/
    )
    message("Command - ${_gen_opvariant_command}")
    add_custom_command(
      COMMENT "Generating ${_opvariant_h} for ${GEN_LIB_NAME}"
      OUTPUT ${_opvariant_h}
      COMMAND ${_gen_opvariant_command}
      DEPENDS ${_oplist_yaml} ${GEN_OPS_SCHEMA_YAML} ${_codegen_tools_srcs}
      WORKING_DIRECTORY ${EXECUTORCH_ROOT}
    )
  endif()

  # Expose the generated YAML path so callers can feed it into
  # gen_selected_max_kernel_num().
  set(gen_selected_ops_output_yaml
      ${_oplist_yaml}
      PARENT_SCOPE
  )
endfunction()

# Generate selected_max_kernel_num.h from one or more selected_operators.yaml
# files. operator_registry.cpp picks the header up via __has_include when the
# user has not explicitly set -DMAX_KERNEL_NUM.
#
# Invoked as gen_selected_max_kernel_num( LIB_NAME lib_name OPLIST_YAMLS yaml1
# [yaml2 ...] )
#
# Exposes ${LIB_NAME}_max_kernel_num_include_dir in the parent scope — add this
# to target_include_directories() on whichever target compiles
# operator_registry.cpp.
function(gen_selected_max_kernel_num)
  set(one_value_args LIB_NAME)
  set(multi_value_args OPLIST_YAMLS)
  cmake_parse_arguments(
    GEN "" "${one_value_args}" "${multi_value_args}" ${ARGN}
  )

  if(NOT GEN_LIB_NAME)
    message(FATAL_ERROR "gen_selected_max_kernel_num: LIB_NAME is required")
  endif()
  if(NOT GEN_OPLIST_YAMLS)
    message(FATAL_ERROR "gen_selected_max_kernel_num: OPLIST_YAMLS is required")
  endif()

  set(_prim_ops_src ${EXECUTORCH_ROOT}/kernels/prim_ops/register_prim_ops.cpp)
  set(_gen_script ${EXECUTORCH_ROOT}/codegen/tools/gen_max_kernel_num.py)
  set(_include_root ${CMAKE_CURRENT_BINARY_DIR}/${GEN_LIB_NAME})
  set(_header
      ${_include_root}/executorch/runtime/kernel/selected_max_kernel_num.h
  )

  set(_yaml_args "")
  foreach(_yaml IN LISTS GEN_OPLIST_YAMLS)
    list(APPEND _yaml_args --oplist-yaml=${_yaml})
  endforeach()

  set(_gen_command
      "${PYTHON_EXECUTABLE}" -m codegen.tools.gen_max_kernel_num ${_yaml_args}
      --prim-ops-source=${_prim_ops_src} --output-path=${_header}
  )

  add_custom_command(
    COMMENT "Computing right-sized MAX_KERNEL_NUM for ${GEN_LIB_NAME}"
    OUTPUT ${_header}
    COMMAND ${_gen_command}
    DEPENDS ${GEN_OPLIST_YAMLS} ${_prim_ops_src} ${_gen_script}
    WORKING_DIRECTORY ${EXECUTORCH_ROOT}
  )
  add_custom_target(${GEN_LIB_NAME}_max_kernel_num_header DEPENDS ${_header})

  set(${GEN_LIB_NAME}_max_kernel_num_include_dir
      ${_include_root}
      PARENT_SCOPE
  )
endfunction()

# Generate a prim ops registration library. By default the library includes only
# operators from SELECTED_OPS_YAML. INCLUDE_ALL_OPS disables prim-op selective
# build and registers every prim op.
function(gen_selected_prim_ops_lib)
  # Parse arguments.
  set(options INCLUDE_ALL_OPS)
  set(one_value_args LIB_NAME SELECTED_OPS_YAML)
  set(multi_value_args DEPS)
  cmake_parse_arguments(
    GEN "${options}" "${one_value_args}" "${multi_value_args}" ${ARGN}
  )

  message(STATUS "Generating selected prim ops lib:")
  message(STATUS "  LIB_NAME: ${GEN_LIB_NAME}")
  message(STATUS "  SELECTED_OPS_YAML: ${GEN_SELECTED_OPS_YAML}")
  message(STATUS "  INCLUDE_ALL_OPS: ${GEN_INCLUDE_ALL_OPS}")
  message(STATUS "  DEPS: ${GEN_DEPS}")

  if(NOT GEN_LIB_NAME)
    message(FATAL_ERROR "gen_selected_prim_ops_lib: LIB_NAME is required")
  endif()
  if(NOT GEN_INCLUDE_ALL_OPS AND NOT GEN_SELECTED_OPS_YAML)
    message(
      FATAL_ERROR
        "gen_selected_prim_ops_lib: SELECTED_OPS_YAML is required unless INCLUDE_ALL_OPS is set"
    )
  endif()

  set(_out_dir ${CMAKE_CURRENT_BINARY_DIR}/${GEN_LIB_NAME})
  file(MAKE_DIRECTORY ${_out_dir})

  # Generate selected operator list if needed.
  set(_sources ${EXECUTORCH_ROOT}/kernels/prim_ops/register_prim_ops.cpp)
  if(NOT GEN_INCLUDE_ALL_OPS)
    set(_selected_prim_ops_header ${_out_dir}/selected_prim_ops.h)
    set(_gen_selected_prim_ops_script
        ${EXECUTORCH_ROOT}/codegen/tools/gen_selected_prim_ops.py
    )
    set(_gen_selected_prim_ops_command
        "${PYTHON_EXECUTABLE}" -m codegen.tools.gen_selected_prim_ops
        --op-selection-yaml-path=${GEN_SELECTED_OPS_YAML}
        --output-dir=${_out_dir}
    )
    add_custom_command(
      COMMENT "Generating selected_prim_ops.h for ${GEN_LIB_NAME}"
      OUTPUT ${_selected_prim_ops_header}
      COMMAND ${_gen_selected_prim_ops_command}
      DEPENDS ${GEN_SELECTED_OPS_YAML} ${_gen_selected_prim_ops_script}
      WORKING_DIRECTORY ${EXECUTORCH_ROOT}
    )
    list(APPEND _sources ${_selected_prim_ops_header})
  endif()

  # Add prim ops registration library.
  add_library(${GEN_LIB_NAME} ${_sources})
  target_include_directories(
    ${GEN_LIB_NAME} PRIVATE ${EXECUTORCH_ROOT}/kernels/prim_ops ${_out_dir}
  )
  if(NOT GEN_INCLUDE_ALL_OPS)
    target_compile_definitions(
      ${GEN_LIB_NAME} PRIVATE ET_PRIM_OPS_SELECTIVE_BUILD
                              EXECUTORCH_ENABLE_PRIM_OPS_SELECTIVE_BUILD
    )
  endif()
  target_link_libraries(${GEN_LIB_NAME} PRIVATE ${GEN_DEPS})
  executorch_target_link_options_shared_lib(${GEN_LIB_NAME})

  # Add prim ops kernel library.
  add_library(
    ${GEN_LIB_NAME}_impl ${EXECUTORCH_ROOT}/kernels/prim_ops/et_copy_index.cpp
                         ${EXECUTORCH_ROOT}/kernels/prim_ops/et_view.cpp
  )
  target_link_libraries(${GEN_LIB_NAME}_impl PRIVATE ${GEN_DEPS})
endfunction()

# Codegen for registering kernels. Kernels are defined in functions_yaml and
# custom_ops_yaml.
#
# Invoked as generate_bindings_for_kernels( LIB_NAME lib_name FUNCTIONS_YAML
# functions_yaml CUSTOM_OPS_YAML custom_ops_yaml [MANUAL_REGISTRATION]
# [REGISTRATION_NAME stable_cpp_name] ). When REGISTRATION_NAME is omitted,
# the existing register_all_kernels() API remains the default.
function(validate_manual_registration_name registration_name)
  if(NOT "${registration_name}" MATCHES "^[A-Za-z_][A-Za-z0-9_]*$" OR
     "${registration_name}" STREQUAL "all"
  )
    message(
      FATAL_ERROR
        "Manual registration REGISTRATION_NAME must be a nonempty C++ identifier other than reserved name 'all': '${registration_name}'"
    )
  endif()
endfunction()

# Keep both CMake entry points on the same mapping of registration mode to
# generated source and headers. A manual target's include root is private to
# that target, while the installed headers retain their executorch/ prefix.
function(registration_generated_files lib_name manual_registration out_dir
         out_source out_headers
)
  if(manual_registration)
    set(_dir ${CMAKE_CURRENT_BINARY_DIR}/${lib_name}/executorch/${lib_name})
    set(_source ${_dir}/RegisterKernelsEverything.cpp)
    set(_headers ${_dir}/RegisterKernels.h ${_dir}/Functions.h ${_dir}/NativeFunctions.h)
  else()
    set(_dir ${CMAKE_CURRENT_BINARY_DIR}/${lib_name})
    set(_source ${_dir}/RegisterCodegenUnboxedKernelsEverything.cpp)
    set(_headers ${_dir}/Functions.h ${_dir}/NativeFunctions.h)
  endif()
  set(${out_dir} ${_dir} PARENT_SCOPE)
  set(${out_source} ${_source} PARENT_SCOPE)
  set(${out_headers} ${_headers} PARENT_SCOPE)
endfunction()

function(generate_bindings_for_kernels)
  set(options ADD_EXCEPTION_BOUNDARY MANUAL_REGISTRATION)
  set(arg_names LIB_NAME FUNCTIONS_YAML CUSTOM_OPS_YAML DTYPE_SELECTIVE_BUILD REGISTRATION_NAME)
  cmake_parse_arguments(GEN "${options}" "${arg_names}" "" ${ARGN})

  message(STATUS "Generating kernel bindings:")
  message(STATUS "  LIB_NAME: ${GEN_LIB_NAME}")
  message(STATUS "  FUNCTIONS_YAML: ${GEN_FUNCTIONS_YAML}")
  message(STATUS "  CUSTOM_OPS_YAML: ${GEN_CUSTOM_OPS_YAML}")
  message(STATUS "  ADD_EXCEPTION_BOUNDARY: ${GEN_ADD_EXCEPTION_BOUNDARY}")
  message(STATUS "  MANUAL_REGISTRATION: ${GEN_MANUAL_REGISTRATION}")
  message(STATUS "  REGISTRATION_NAME: ${GEN_REGISTRATION_NAME}")
  message(STATUS "  DTYPE_SELECTIVE_BUILD: ${GEN_DTYPE_SELECTIVE_BUILD}")

  if(GEN_MANUAL_REGISTRATION)
    if(NOT GEN_LIB_NAME)
      message(FATAL_ERROR "Manual registration LIB_NAME is required")
    endif()
    if("REGISTRATION_NAME" IN_LIST GEN_KEYWORDS_MISSING_VALUES)
      message(FATAL_ERROR "Manual registration REGISTRATION_NAME must not be empty")
    endif()
    if(DEFINED GEN_REGISTRATION_NAME)
      validate_manual_registration_name("${GEN_REGISTRATION_NAME}")
    endif()
  elseif(DEFINED GEN_REGISTRATION_NAME)
    message(FATAL_ERROR "REGISTRATION_NAME requires MANUAL_REGISTRATION")
  endif()
  # Command to generate selected_operators.yaml from custom_ops.yaml.
  file(GLOB_RECURSE _codegen_templates "${EXECUTORCH_ROOT}/codegen/templates/*")

  registration_generated_files(
    "${GEN_LIB_NAME}" "${GEN_MANUAL_REGISTRATION}" _out_dir
    _registration_source _registration_headers
  )
  # By default selective build output is selected_operators.yaml
  set(_oplist_yaml ${CMAKE_CURRENT_BINARY_DIR}/${GEN_LIB_NAME}/selected_operators.yaml)

  # If dtype selective build is enable, force header file to be preserved
  if(GEN_DTYPE_SELECTIVE_BUILD)
    set(_opvariant_h ${CMAKE_CURRENT_BINARY_DIR}/${GEN_LIB_NAME}/selected_op_variants.h)
  else()
    set(_opvariant_h "")
  endif()

  # Command to codegen C++ wrappers to register custom ops to both PyTorch and
  # Executorch runtime.
  execute_process(
    COMMAND
      "${PYTHON_EXECUTABLE}" -c
      "import torchgen;import os; print(os.path.dirname(torchgen.__file__))"
    OUTPUT_VARIABLE torchgen-out
    ERROR_VARIABLE torchgen-out-error
    RESULT_VARIABLE torchgen-result
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  file(GLOB_RECURSE _torchgen_srcs "${torchgen-out}/*.py")
  # Not using module executorch.codegen.gen because it's not installed yet.
  set(_gen_command
      "${PYTHON_EXECUTABLE}" -m codegen.gen
      --source-path=${EXECUTORCH_ROOT}/codegen --install-dir=${_out_dir}
      --tags-path=${torchgen-out}/packaged/ATen/native/tags.yaml
      --aten-yaml-path=${torchgen-out}/packaged/ATen/native/native_functions.yaml
      --op-selection-yaml-path=${_oplist_yaml}
  )
  if(GEN_ADD_EXCEPTION_BOUNDARY)
    set(_gen_command "${_gen_command}" --add-exception-boundary)
  endif()
  if(GEN_MANUAL_REGISTRATION)
    list(APPEND _gen_command --manual-registration)
    if(DEFINED GEN_REGISTRATION_NAME)
      list(APPEND _gen_command --manual-registration-lib-name=${GEN_REGISTRATION_NAME})
    endif()
  endif()

  set(_gen_command_sources ${_registration_source} ${_registration_headers})

  if(GEN_FUNCTIONS_YAML)
    list(APPEND _gen_command --functions-yaml-path=${GEN_FUNCTIONS_YAML})
  endif()
  if(GEN_CUSTOM_OPS_YAML)
    list(APPEND _gen_command --custom-ops-yaml-path=${GEN_CUSTOM_OPS_YAML})
    list(APPEND _gen_command_sources ${_out_dir}/RegisterCPUCustomOps.cpp
         ${_out_dir}/RegisterSchema.cpp ${_out_dir}/CustomOpsNativeFunctions.h
    )
  endif()

  add_custom_command(
    COMMENT "Generating code for kernel registration"
    OUTPUT ${_gen_command_sources}
    COMMAND ${_gen_command}
    DEPENDS ${_oplist_yaml} ${_opvariant_h} ${GEN_CUSTOM_OPS_YAML}
            ${GEN_FUNCTIONS_YAML} ${_codegen_templates} ${_torchgen_srcs}
    WORKING_DIRECTORY ${EXECUTORCH_ROOT}
  )
  # Source-file GENERATED properties and custom commands are directory-scoped.
  # A separate target lets gen_operators_lib() consume these outputs from a
  # sibling CMake directory without losing the generation dependency.
  string(SHA1 _codegen_id "${CMAKE_CURRENT_BINARY_DIR}|${GEN_LIB_NAME}")
  set(_codegen_target executorch_registration_codegen_${_codegen_id})
  add_custom_target(${_codegen_target} DEPENDS ${_gen_command_sources})
  set(_registration_property "EXECUTORCH_REGISTRATION_${GEN_LIB_NAME}")
  get_property(
    _registration_defined GLOBAL PROPERTY "${_registration_property}_SOURCE" SET
  )
  if(_registration_defined)
    message(FATAL_ERROR "Kernel bindings for ${GEN_LIB_NAME} were already generated")
  endif()
  set_property(
    GLOBAL PROPERTY "${_registration_property}_SOURCE" "${_registration_source}"
  )
  set_property(
    GLOBAL PROPERTY "${_registration_property}_HEADERS" "${_registration_headers}"
  )
  set_property(GLOBAL PROPERTY "${_registration_property}_OUT_DIR" "${_out_dir}")
  set_property(
    GLOBAL PROPERTY "${_registration_property}_BUILD_ROOT"
                    "${CMAKE_CURRENT_BINARY_DIR}/${GEN_LIB_NAME}"
  )
  set_property(
    GLOBAL PROPERTY "${_registration_property}_MANUAL" "${GEN_MANUAL_REGISTRATION}"
  )
  set_property(
    GLOBAL PROPERTY "${_registration_property}_TARGET" "${_codegen_target}"
  )
  # Make generated file list available in parent scope
  set(gen_command_sources
      ${_gen_command_sources}
      PARENT_SCOPE
  )
endfunction()

# Generate an AOT lib for registering custom ops into PyTorch
function(gen_custom_ops_aot_lib)
  cmake_parse_arguments(GEN "" "LIB_NAME" "KERNEL_SOURCES" ${ARGN})
  message(STATUS "Generating custom ops aot lib:")
  message(STATUS "  LIB_NAME: ${GEN_LIB_NAME}")
  foreach(SOURCE IN LISTS GEN_KERNEL_SOURCES)
    message(STATUS "  KERNEL_SOURCE: ${SOURCE}")
  endforeach()

  set(_out_dir ${CMAKE_CURRENT_BINARY_DIR}/${GEN_LIB_NAME})
  add_library(
    ${GEN_LIB_NAME} SHARED
    ${_out_dir}/RegisterCPUCustomOps.cpp ${_out_dir}/RegisterSchema.cpp
    ${_out_dir}/CustomOpsNativeFunctions.h "${GEN_KERNEL_SOURCES}"
  )
  find_package_torch()
  # This lib uses ATen lib, so we explicitly enable rtti and exceptions.
  target_compile_options(${GEN_LIB_NAME} PRIVATE -frtti -fexceptions)
  # ATen headers require C++20.
  set_target_properties(${GEN_LIB_NAME} PROPERTIES CXX_STANDARD 20)
  target_compile_definitions(${GEN_LIB_NAME} PRIVATE USE_ATEN_LIB=1)
  executorch_target_use_torch_headers(${GEN_LIB_NAME})
  # torch would record libtorch_cuda with a CUDA build of PyTorch, so a CPU-only
  # torch could not load this. torch_cpu_library does not.
  target_link_libraries(${GEN_LIB_NAME} PRIVATE torch_cpu_library)

  executorch_target_link_options_shared_lib(${GEN_LIB_NAME})
  if(TARGET portable_lib)
    target_link_libraries(${GEN_LIB_NAME} PRIVATE portable_lib)
  elseif(TARGET executorch_shared)
    # Named here as well as retained below, because a PRIVATE link does not
    # carry the runtime's include directories and compile definitions, and a
    # shared build without the pybind extension would then compile against no
    # runtime headers.
    target_link_libraries(${GEN_LIB_NAME} PRIVATE executorch_shared)
  else()
    target_link_libraries(${GEN_LIB_NAME} PRIVATE executorch_core)
  endif()
  executorch_target_link_shared_runtime(${GEN_LIB_NAME})
endfunction()

# Generate a runtime lib for registering operators in Executorch
#
# SHARED opts this library into being a shared object. It is opt-in because most
# callers want the default static library, and only the one shipped in the wheel
# needs to be shared so a process has a single copy of the kernels.
function(gen_operators_lib)
  set(options SHARED MANUAL_REGISTRATION)
  set(multi_arg_names KERNEL_LIBS DEPS DTYPE_SELECTIVE_BUILD)
  cmake_parse_arguments(
    GEN "${options}" "LIB_NAME" "${multi_arg_names}" ${ARGN}
  )

  message(STATUS "Generating operator lib:")
  message(STATUS "  LIB_NAME: ${GEN_LIB_NAME}")
  message(STATUS "  KERNEL_LIBS: ${GEN_KERNEL_LIBS}")
  message(STATUS "  DEPS: ${GEN_DEPS}")
  message(STATUS "  MANUAL_REGISTRATION: ${GEN_MANUAL_REGISTRATION}")
  message(STATUS "  DTYPE_SELECTIVE_BUILD: ${GEN_DTYPE_SELECTIVE_BUILD}")

  if(GEN_MANUAL_REGISTRATION)
    if(NOT GEN_LIB_NAME)
      message(FATAL_ERROR "Manual registration LIB_NAME is required")
    endif()
  endif()
  set(_registration_property "EXECUTORCH_REGISTRATION_${GEN_LIB_NAME}")
  get_property(
    _registration_defined GLOBAL PROPERTY "${_registration_property}_SOURCE" SET
  )
  if(NOT _registration_defined)
    message(
      FATAL_ERROR
        "${GEN_LIB_NAME}: call generate_bindings_for_kernels() before gen_operators_lib() with matching MANUAL_REGISTRATION options on both calls"
    )
  endif()
  get_property(_registration_manual GLOBAL PROPERTY "${_registration_property}_MANUAL")
  if(NOT "${_registration_manual}" STREQUAL "${GEN_MANUAL_REGISTRATION}")
    message(
      FATAL_ERROR
        "${GEN_LIB_NAME}: call generate_bindings_for_kernels() before gen_operators_lib() with matching MANUAL_REGISTRATION options on both calls"
    )
  endif()
  get_property(_registration_source GLOBAL PROPERTY "${_registration_property}_SOURCE")
  get_property(_registration_headers GLOBAL PROPERTY "${_registration_property}_HEADERS")
  get_property(_out_dir GLOBAL PROPERTY "${_registration_property}_OUT_DIR")
  get_property(_build_root GLOBAL PROPERTY "${_registration_property}_BUILD_ROOT")
  get_property(_codegen_target GLOBAL PROPERTY "${_registration_property}_TARGET")
  # Mark foreign-directory generated files here too: their original source
  # properties are not visible in the directory creating this library.
  set_source_files_properties(
    ${_registration_source} ${_registration_headers} PROPERTIES GENERATED TRUE
  )
  if(GEN_DTYPE_SELECTIVE_BUILD)
    set(_opvariant_h ${_build_root}/selected_op_variants.h)
  endif()

  if(GEN_SHARED)
    add_library(${GEN_LIB_NAME} SHARED)
    # The caller names the library and sets its version, because the shipped
    # name describes what the library provides rather than which generation
    # target produced it, and only the caller knows that.
    #
    # Ships beside the runtime in the wheel's lib/ directory.
    executorch_target_shipped_runtime_path(${GEN_LIB_NAME})
  else()
    add_library(${GEN_LIB_NAME})
  endif()
  add_dependencies(${GEN_LIB_NAME} ${_codegen_target})

  set(_srcs_list ${_registration_source} ${_registration_headers})
  if(GEN_DTYPE_SELECTIVE_BUILD)
    list(APPEND _srcs_list ${_opvariant_h})
  endif()
  target_sources(${GEN_LIB_NAME} PRIVATE ${_srcs_list})
  if(GEN_MANUAL_REGISTRATION)
    target_link_libraries(${GEN_LIB_NAME} PUBLIC ${GEN_DEPS})
  else()
    target_link_libraries(${GEN_LIB_NAME} PRIVATE ${GEN_DEPS})
  endif()
  # Resolve the runtime from the shared library rather than from the static core
  # in GEN_DEPS. Linking the static core gives this library its own copy of the
  # operator table, so its static initializer registers into a table nothing
  # else reads and the operators appear missing at run time.
  #
  # Only when this target is itself shared. On a static target the retention
  # helper cannot work: PRIVATE link options are dropped on a static library, so
  # the --no-as-needed scope never reaches whatever links it, and the helper is
  # fatal on that rather than pretending. A static operators library is
  # extracted whole into its consumer, and the consumer is what retains the
  # runtime, so there is nothing to do here. It still needs the runtime's
  # headers, which come through GEN_DEPS.
  if(GEN_SHARED)
    executorch_target_link_shared_runtime(${GEN_LIB_NAME})
  endif()
  set(portable_kernels_check "portable_kernels")
  if(GEN_KERNEL_LIBS)

    set(_common_compile_options -Wno-deprecated-declarations
                                -ffunction-sections -fdata-sections -Os
    )

    if(GEN_DTYPE_SELECTIVE_BUILD)
      if("${portable_kernels_check}" IN_LIST GEN_KERNEL_LIBS)
        list(REMOVE_ITEM GEN_KERNEL_LIBS ${portable_kernels_check})

        # Build kernels_util_all_deps, since later selected_portable_kernels
        # depends on it
        list(TRANSFORM _kernels_util_all_deps__srcs
             PREPEND "${EXECUTORCH_ROOT}/"
        )
        add_library(
          selected_kernels_util_all_deps ${_kernels_util_all_deps__srcs}
        )
        target_link_libraries(
          selected_kernels_util_all_deps PRIVATE executorch_core
        )
        target_include_directories(
          selected_kernels_util_all_deps PUBLIC ${_common_include_directories}
        )
        target_compile_definitions(
          selected_kernels_util_all_deps
          PUBLIC C10_USING_CUSTOM_GENERATED_MACROS
        )
        target_compile_options(
          selected_kernels_util_all_deps PUBLIC ${_common_compile_options}
        )

        # Build selected_portable_kernels
        list(TRANSFORM _portable_kernels__srcs PREPEND "${EXECUTORCH_ROOT}/")
        add_library(selected_portable_kernels ${_portable_kernels__srcs})
        target_link_libraries(
          selected_portable_kernels PRIVATE executorch_core
                                            selected_kernels_util_all_deps
        )
        target_compile_options(
          selected_portable_kernels PUBLIC ${_common_compile_options}
        )
        target_include_directories(
          selected_portable_kernels
          PRIVATE ${_build_root}/
        )

        # Make sure the header is generated before compiling the library
        add_dependencies(selected_portable_kernels ${GEN_LIB_NAME})
        # Create a custom target for the header to ensure proper dependency
        # tracking
        add_custom_target(
          selected_portable_kernels_header DEPENDS ${_opvariant_h}
        )
        add_dependencies(
          selected_portable_kernels selected_portable_kernels_header
        )
        # Apply the compile definition for dtype selective build
        target_compile_definitions(
          selected_portable_kernels PRIVATE EXECUTORCH_SELECTIVE_BUILD_DTYPE=1
        )

        target_link_libraries(${GEN_LIB_NAME} PUBLIC selected_portable_kernels)
      else()
        message(
          FATAL_ERROR
            "Currently dtype selective build is only supported for portable_kernels but {${GEN_KERNEL_LIBS}} were provided!"
        )
      endif()
    endif()

    # After removing portable_kernels, test if there are other kernel libs
    # provided
    if(GEN_KERNEL_LIBS)
      target_link_libraries(${GEN_LIB_NAME} PUBLIC ${GEN_KERNEL_LIBS})
    endif()
  endif()

  executorch_target_link_options_shared_lib(${GEN_LIB_NAME})
  set(_generated_headers ${_registration_headers})
  if(GEN_MANUAL_REGISTRATION)
    if(GEN_SHARED)
      target_compile_definitions(
        ${GEN_LIB_NAME} PRIVATE EXECUTORCH_MANUAL_REGISTRATION_BUILD_SHARED
      )
      target_compile_definitions(
        ${GEN_LIB_NAME} INTERFACE EXECUTORCH_MANUAL_REGISTRATION_USE_SHARED
      )
    endif()
  endif()
  if(GEN_DTYPE_SELECTIVE_BUILD)
    list(APPEND _generated_headers ${_opvariant_h})
  endif()
  if(GEN_MANUAL_REGISTRATION)
    include(GNUInstallDirs)
    target_include_directories(
      ${GEN_LIB_NAME}
      INTERFACE $<BUILD_INTERFACE:${_build_root}>
                $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    # A header file set keeps the install decision with install(TARGETS), and
    # preserves executorch/<lib>/ paths for both build and installed consumers.
    target_sources(
      ${GEN_LIB_NAME} PUBLIC FILE_SET HEADERS
      BASE_DIRS ${_build_root}
      FILES ${_registration_headers}
    )
  else()
    set_target_properties(
      ${GEN_LIB_NAME} PROPERTIES PUBLIC_HEADER "${_generated_headers}"
    )
  endif()
endfunction()

# Merge two kernel yaml files, prioritizing functions from FUNCTIONS_YAML and
# taking functions from FALLBACK_YAML when no implementation is found. This
# corresponds to the merge_yaml buck implementation in codegen/tools.
function(merge_yaml)
  set(arg_names FUNCTIONS_YAML FALLBACK_YAML OUTPUT_DIR)
  cmake_parse_arguments(GEN "" "${arg_names}" "" ${ARGN})
  message(STATUS "Merging kernel yaml files:")
  message(STATUS "  FUNCTIONS_YAML: ${GEN_FUNCTIONS_YAML}")
  message(STATUS "  FALLBACK_YAML: ${GEN_FALLBACK_YAML}")
  message(STATUS "  OUTPUT_DIR: ${GEN_OUTPUT_DIR}")

  set(_gen_command
      "${PYTHON_EXECUTABLE}" -m codegen.tools.merge_yaml
      --functions_yaml_path=${GEN_FUNCTIONS_YAML}
      --fallback_yaml_path=${GEN_FALLBACK_YAML} --output_dir=${GEN_OUTPUT_DIR}
  )

  add_custom_command(
    COMMENT "Merging kernel yaml files"
    OUTPUT ${GEN_OUTPUT_DIR}/merged.yaml
    COMMAND ${_gen_command}
    DEPENDS ${GEN_FUNCTIONS_YAML} ${GEN_FALLBACK_YAML}
    WORKING_DIRECTORY ${EXECUTORCH_ROOT}
  )

  # Mark the file as generated to allow it to be referenced from other
  # CMakeLists in the project.
  set_source_files_properties(
    ${GEN_OUTPUT_DIR}/merged.yaml PROPERTIES GENERATED TRUE
  )
endfunction()

# Append the file list in the variable named `name` in build/build_variables.bzl
# to the variable named `outputvar` in the caller's scope.
function(executorch_append_filelist name outputvar)
  # configure_file adds its input to the list of CMAKE_RERUN dependencies
  configure_file(
    ${EXECUTORCH_ROOT}/shim_et/xplat/executorch/build/build_variables.bzl
    ${PROJECT_BINARY_DIR}/build_variables.bzl COPYONLY
  )
  if(NOT PYTHON_EXECUTABLE)
    resolve_python_executable()
  endif()
  execute_process(
    COMMAND
      "${PYTHON_EXECUTABLE}" -c
      "exec(open('${EXECUTORCH_ROOT}/shim_et/xplat/executorch/build/build_variables.bzl').read());print(';'.join(${name}))"
    WORKING_DIRECTORY "${_rootdir}"
    RESULT_VARIABLE _retval
    OUTPUT_VARIABLE _tempvar
    ERROR_VARIABLE _stderr
  )
  if(NOT _retval EQUAL 0)
    message(
      FATAL_ERROR
        "Failed to fetch filelist ${name} from build_variables.bzl with output ${_tempvar} and stderr ${_stderr}"
    )
  endif()
  string(REPLACE "\n" "" _tempvar "${_tempvar}")
  list(APPEND ${outputvar} ${_tempvar})
  set(${outputvar}
      "${${outputvar}}"
      PARENT_SCOPE
  )
endfunction()

function(executorch_load_build_variables)
  set(EXECUTORCH_BUILD_VARIABLES_FILELISTS
      EXECUTORCH_SRCS
      EXECUTORCH_CORE_SRCS
      PORTABLE_KERNELS_SRCS
      KERNELS_UTIL_ALL_DEPS_SRCS
      OPTIMIZED_KERNELS_SRCS
      QUANTIZED_KERNELS_SRCS
      OPTIMIZED_CPUBLAS_SRCS
      OPTIMIZED_NATIVE_CPU_OPS_SRCS
      TEST_BACKEND_COMPILER_LIB_SRCS
      EXTENSION_DATA_LOADER_SRCS
      EXTENSION_EVALUE_UTIL_SRCS
      EXTENSION_FLAT_TENSOR_SRCS
      EXTENSION_MEMORY_ALLOCATOR_SRCS
      EXTENSION_MODULE_SRCS
      EXTENSION_NAMED_DATA_MAP_SRCS
      EXTENSION_RUNNER_UTIL_SRCS
      EXTENSION_LLM_RUNNER_SRCS
      EXTENSION_TENSOR_SRCS
      EXTENSION_THREADPOOL_SRCS
      EXTENSION_TRAINING_SRCS
      TRAIN_XOR_SRCS
      EXECUTOR_RUNNER_SRCS
      SIZE_TEST_SRCS
      XNN_EXECUTOR_RUNNER_SRCS
      XNNPACK_BACKEND_SRCS
      XNNPACK_PROFILER_SRCS
      XNNPACK_SCHEMA_SRCS
      CPU_BACKEND_SRCS
      VULKAN_SCHEMA_SRCS
      CUSTOM_OPS_SRCS
      LLAMA_RUNNER_SRCS
  )
  set(EXECUTORCH_BUILD_VARIABLES_VARNAMES
      _executorch__srcs
      _executorch_core__srcs
      _portable_kernels__srcs
      _kernels_util_all_deps__srcs
      _optimized_kernels__srcs
      _quantized_kernels__srcs
      _optimized_cpublas__srcs
      _optimized_native_cpu_ops__srcs
      _test_backend_compiler_lib__srcs
      _extension_data_loader__srcs
      _extension_evalue_util__srcs
      _extension_flat_tensor__srcs
      _extension_memory_allocator__srcs
      _extension_module__srcs
      _extension_named_data_map__srcs
      _extension_runner_util__srcs
      _extension_llm_runner__srcs
      _extension_tensor__srcs
      _extension_threadpool__srcs
      _extension_training__srcs
      _train_xor__srcs
      _executor_runner__srcs
      _size_test__srcs
      _xnn_executor_runner__srcs
      _xnnpack_backend__srcs
      _xnnpack_profiler__srcs
      _xnnpack_schema__srcs
      _cpu_backend__srcs
      _vulkan_schema__srcs
      _custom_ops__srcs
      _llama_runner__srcs
  )
  foreach(filelist_and_varname IN
          ZIP_LISTS EXECUTORCH_BUILD_VARIABLES_FILELISTS
          EXECUTORCH_BUILD_VARIABLES_VARNAMES
  )
    executorch_append_filelist(
      ${filelist_and_varname_0} "${filelist_and_varname_1}"
    )
    set(${filelist_and_varname_1}
        "${${filelist_and_varname_1}}"
        PARENT_SCOPE
    )
  endforeach()
endfunction()
