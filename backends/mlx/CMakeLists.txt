#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#

cmake_minimum_required(VERSION 3.19)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

# Source root directory for executorch.
if(NOT EXECUTORCH_ROOT)
  set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
endif()

include(${EXECUTORCH_ROOT}/tools/cmake/Utils.cmake)

set(_common_compile_options -Wall -Werror -Wno-deprecated-declarations)

# Sanitizer flags (asan + ubsan) for security hardening — CI only. Enable via:
# cmake --preset mlx-release -DEXECUTORCH_MLX_ENABLE_SANITIZERS=ON
option(EXECUTORCH_MLX_ENABLE_SANITIZERS
       "Enable ASan + UBSan for MLX delegate and tests" OFF
)
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  list(APPEND _common_compile_options -fsanitize=address,undefined
       -fno-omit-frame-pointer
  )
  set(_mlx_sanitizer_link_options -fsanitize=address,undefined)
endif()

# -----------------------------------------------------------------------------
# Code generation from schema.fbs
# -----------------------------------------------------------------------------
#
# The generate.py script generates all code from schema.fbs: Python:
# mlx_graph_schema.py, _generated_serializers.py, _generated/ C++: MLXLoader.h,
# MLXLoader.cpp, schema_generated.h
#
# We run generate.py at build time so these files don't need to be checked in.
# -----------------------------------------------------------------------------

set(_mlx_generate_script
    "${CMAKE_CURRENT_SOURCE_DIR}/serialization/generate.py"
)
set(_mlx_schema_fbs "${CMAKE_CURRENT_SOURCE_DIR}/serialization/schema.fbs")

# Generated C++ files that we need for compilation
set(_mlx_generated_cpp_files
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/schema_generated.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/MLXLoader.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/MLXLoader.cpp"
)

# Generated Python files (tracked for dependency purposes)
set(_mlx_generated_python_files
    "${CMAKE_CURRENT_SOURCE_DIR}/serialization/mlx_graph_schema.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/serialization/_generated_serializers.py"
)

# Run generate.py to create all generated files from schema.fbs Find Python -
# prefer Python3_EXECUTABLE if set (from FindPython3), otherwise use
# PYTHON_EXECUTABLE
if(Python3_EXECUTABLE)
  set(_python_executable ${Python3_EXECUTABLE})
elseif(PYTHON_EXECUTABLE)
  set(_python_executable ${PYTHON_EXECUTABLE})
else()
  find_package(
    Python3
    COMPONENTS Interpreter
    REQUIRED
  )
  set(_python_executable ${Python3_EXECUTABLE})
endif()

add_custom_command(
  OUTPUT ${_mlx_generated_cpp_files} ${_mlx_generated_python_files}
  COMMAND ${_python_executable} ${_mlx_generate_script} --flatc
          $<TARGET_FILE:flatc>
  WORKING_DIRECTORY ${EXECUTORCH_ROOT}
  DEPENDS ${_mlx_schema_fbs} ${_mlx_generate_script} flatc
  COMMENT "Generating MLX delegate code from schema.fbs"
  VERBATIM
)

# Custom target to trigger generation
add_custom_target(
  mlx_generate_code DEPENDS ${_mlx_generated_cpp_files}
                            ${_mlx_generated_python_files}
)

# Interface library for schema includes
add_library(mlx_schema INTERFACE)
add_dependencies(mlx_schema mlx_generate_code)
target_include_directories(
  mlx_schema
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/runtime>
    $<BUILD_INTERFACE:${EXECUTORCH_ROOT}/third-party/flatbuffers/include>
)

# -----------------------------------------------------------------------------
# MLX dependency (from submodule)
# -----------------------------------------------------------------------------

set(MLX_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third-party/mlx)

# Check that submodule is initialized
if(NOT EXISTS "${MLX_SOURCE_DIR}/CMakeLists.txt")
  message(
    FATAL_ERROR "MLX submodule not initialized.\n"
                "Run: git submodule update --init backends/mlx/third-party/mlx"
  )
endif()

# Validate deployment target - MLX requires macOS 14.0+ / iOS 17.0+
#
# The macOS preset uses ios.toolchain.cmake (with PLATFORM=MAC_ARM64), so
# DEPLOYMENT_TARGET is set for both macOS and iOS builds. We check PLATFORM to
# distinguish them rather than relying on which variable is set.
set(_mlx_deployment_target_ok TRUE)
if(PLATFORM AND PLATFORM MATCHES "^MAC")
  # macOS build via ios.toolchain.cmake (e.g., MAC_ARM64, MAC_UNIVERSAL)
  if(DEPLOYMENT_TARGET)
    set(_mlx_dt_value ${DEPLOYMENT_TARGET})
  elseif(CMAKE_OSX_DEPLOYMENT_TARGET)
    set(_mlx_dt_value ${CMAKE_OSX_DEPLOYMENT_TARGET})
  endif()
  if(_mlx_dt_value AND _mlx_dt_value VERSION_LESS "14.0")
    set(_mlx_deployment_target_ok FALSE)
    set(_mlx_deployment_target_value ${_mlx_dt_value})
    set(_mlx_deployment_target_min "14.0")
  endif()
elseif(DEPLOYMENT_TARGET)
  # iOS/tvOS/watchOS/visionOS builds via ios.toolchain.cmake
  if(DEPLOYMENT_TARGET VERSION_LESS "17.0")
    set(_mlx_deployment_target_ok FALSE)
    set(_mlx_deployment_target_value ${DEPLOYMENT_TARGET})
    set(_mlx_deployment_target_min "17.0")
  endif()
elseif(CMAKE_OSX_DEPLOYMENT_TARGET)
  # Plain macOS build (no ios.toolchain.cmake)
  if(CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS "14.0")
    set(_mlx_deployment_target_ok FALSE)
    set(_mlx_deployment_target_value ${CMAKE_OSX_DEPLOYMENT_TARGET})
    set(_mlx_deployment_target_min "14.0")
  endif()
endif()

if(NOT _mlx_deployment_target_ok)
  message(
    FATAL_ERROR
      "MLX requires deployment target >= ${_mlx_deployment_target_min}, got ${_mlx_deployment_target_value}.\n"
      "Either increase the deployment target or disable MLX with -DEXECUTORCH_BUILD_MLX=OFF"
  )
endif()

# Build MLX in its own isolated CMake scope via ExternalProject, then consume it
# as a prebuilt static lib through an imported target (see below). Building MLX
# with add_subdirectory would drop its whole project into ExecuTorch's
# target/option namespace, which collides with shared deps MLX fetches (e.g.
# nlohmann_json) and leaks MLX's MLX_BUILD_* options into our cache. The
# isolated scope runs MLX's FetchContent in its own namespace, so dependency
# collisions do not require patching. The platform packaging patches below are
# still applied before the external configure step.
include(ExternalProject)

set(_mlx_binary_dir ${CMAKE_CURRENT_BINARY_DIR}/mlx)
set(_mlx_static_lib ${_mlx_binary_dir}/libmlx.a)
# With MLX_METAL_JIT=ON, MLX does not install the metallib; it is produced in
# the build tree at this path.
set(_mlx_metallib ${_mlx_binary_dir}/mlx/backend/metal/kernels/mlx.metallib)

message(
  STATUS "Building MLX from submodule (ExternalProject): ${MLX_SOURCE_DIR}"
)
# Local patches applied to the MLX submodule before its build. Kept minimal and
# idempotent (patches/apply.sh reverse-checks each before applying); a context
# mismatch after an MLX bump fails loudly rather than silently no-op'ing. See
# each patch file under patches/ for its rationale.
set(_mlx_patches
    ${CMAKE_CURRENT_SOURCE_DIR}/patches/mlx_metal_sdk_per_platform.patch
    ${CMAKE_CURRENT_SOURCE_DIR}/patches/mlx_metal_jit_nax_runtime_gate.patch
)

# Prefer the preset's per-slice DEPLOYMENT_TARGET; fall back to the toolchain
# value.
if(DEPLOYMENT_TARGET)
  set(_mlx_osx_deployment_target ${DEPLOYMENT_TARGET})
else()
  set(_mlx_osx_deployment_target ${CMAKE_OSX_DEPLOYMENT_TARGET})
endif()

# The sub-build is forced to a single-config generator (Unix Makefiles), which
# reads CMAKE_BUILD_TYPE, not the --config passed to the parent. Follow the
# active configuration through $<CONFIG>, which resolves to the config being
# built under a multi-config parent (Xcode) and to CMAKE_BUILD_TYPE under a
# single-config one. It is empty only for a bare single-config parent that set
# no type, so default that case to Release rather than compile MLX with no
# optimization.
set(_mlx_build_type "$<IF:$<BOOL:$<CONFIG>>,$<CONFIG>,Release>")

# Decide the MLX sub-build's build command, consumed by BUILD_COMMAND below. An
# empty value leaves ExternalProject's default in place, which is only the right
# choice for a Makefiles parent: ExternalProject emits `$(MAKE)` (inheriting the
# parent's jobserver) only when the PARENT generator matches "Make". Under Xcode
# or Ninja it emits a bare `cmake --build`, with no -j and no jobserver, so MLX
# would compile on one core. Name a job count there; a bare --parallel with no
# number would expand to `make -j`, unbounded.
cmake_host_system_information(
  RESULT _mlx_host_cores QUERY NUMBER_OF_LOGICAL_CORES
)
if(CMAKE_GENERATOR MATCHES "Make")
  set(_mlx_build_command "")
else()
  set(_mlx_build_command ${CMAKE_COMMAND} --build <BINARY_DIR> --parallel
                         ${_mlx_host_cores}
  )
endif()

ExternalProject_Add(
  mlx_external
  SOURCE_DIR ${MLX_SOURCE_DIR}
  BINARY_DIR ${_mlx_binary_dir}
  # Force a single-config generator for the sub-build. The parent Apple build
  # uses the Xcode generator, which is multi-config and would place libmlx.a in
  # a per-config subdirectory (mlx/Debug/libmlx.a). The paths below that consume
  # the archive expect it flat at ${_mlx_binary_dir}/libmlx.a, the way a
  # single-config generator emits it, which is also how the wheel build already
  # produces it.
  CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS "-DCMAKE_BUILD_TYPE=${_mlx_build_type}"
             -DCMAKE_CXX_STANDARD=${CMAKE_CXX_STANDARD}
             # Feed the preset's per-slice DEPLOYMENT_TARGET in as
             # CMAKE_OSX_DEPLOYMENT_TARGET: the ios.toolchain does not reliably
             # carry it to this sub-build, and the shader-flag patch reads
             # CMAKE_OSX_DEPLOYMENT_TARGET to stamp the metallib's minimum OS
             # version, so without this the iOS metallib gets the wrong floor.
             -DCMAKE_OSX_DEPLOYMENT_TARGET=${_mlx_osx_deployment_target}
             -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
             -DPLATFORM=${PLATFORM}
             -DDEPLOYMENT_TARGET=${DEPLOYMENT_TARGET}
             # We only need the static Metal C++ library.
             -DMLX_BUILD_METAL=ON
             -DMLX_BUILD_CPU=OFF
             -DMLX_BUILD_CUDA=OFF
             -DMLX_BUILD_SHARED_LIBS=OFF
             # Shared delegates must expose the runtime they bundle to
             # consumers.
             -DMLX_EXPORT_ALL_SYMBOLS=${EXECUTORCH_BUILD_SHARED}
             -DMLX_BUILD_PYTHON_BINDINGS=OFF
             -DMLX_BUILD_PYTHON_STUBS=OFF
             -DMLX_BUILD_TESTS=OFF
             -DMLX_BUILD_EXAMPLES=OFF
             -DMLX_BUILD_BENCHMARKS=OFF
             -DMLX_BUILD_GGUF=OFF
             -DMLX_BUILD_SAFETENSORS=OFF
             -DMLX_METAL_JIT=ON
  # MLX's own install() does not emit libmlx.a where we consume it or the
  # metallib at all, so skip the install step and read both from the build tree.
  INSTALL_COMMAND ""
  # Build in parallel, but only where it is needed and always with a job count.
  # Under the multi-config Xcode parent the generated sub-build step is `cmake
  # --build . --config <cfg>` with no -j and no jobserver to inherit, so MLX
  # would compile fully serially. Under a single-config parent the default build
  # command is `$(MAKE)`, which already inherits the parent's jobserver, so
  # overriding it there would break that and serialize MLX instead. A bare
  # --parallel with no number expands to `make -j`, unbounded, so name a count.
  BUILD_COMMAND ${_mlx_build_command}
  # ExternalProject stamps its build, so a bare MLX submodule bump (git
  # submodule update) would not invalidate the stamp and we'd link a stale
  # libmlx.a with no signal. BUILD_ALWAYS reruns the build step every configure;
  # it is a fast no-op under Ninja when nothing changed.
  BUILD_ALWAYS ON
  # Required so Ninja knows these are produced by the external build.
  BUILD_BYPRODUCTS ${_mlx_static_lib} ${_mlx_metallib}
)

# ExternalProject stamps the patch step and BUILD_ALWAYS does not re-run it, so
# a reused build directory whose MLX source was reset (patches reverted) would
# recompile an unpatched MLX and silently drop the iOS Metal SDK selection.
# Re-apply the patches on every build; apply.sh is idempotent (it reverse-checks
# each patch, skipping those already applied). DEPENDERS configure, not build:
# mlx_metal_sdk_per_platform.patch edits the sub-project's own CMake to select
# the Metal SDK, so it must land before the sub-configure runs. That means the
# sub-configure re-runs on each build, which is the price of the ordering.
ExternalProject_Add_Step(
  mlx_external reapply_patches
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/patches/apply.sh ${MLX_SOURCE_DIR}
          ${_mlx_patches}
  DEPENDEES patch
  DEPENDERS configure
  ALWAYS 1
)

# Imported target for the MLX static library produced by mlx_external. A static
# libmlx.a carries no transitive link deps, so re-add the frameworks MLX itself
# links (mirrors third-party/mlx/CMakeLists.txt:209). CPU is OFF, so Accelerate
# is not needed.
add_library(mlx STATIC IMPORTED GLOBAL)
set_target_properties(mlx PROPERTIES IMPORTED_LOCATION ${_mlx_static_lib})
# Headers come from the submodule source tree (always present), not the build
# dir, so mlxdelegate compilation cannot race the external build. Verified: MLX
# emits no public headers into the build tree (version.h is checked in; the
# version string is a compile-def on version.cpp), so the source dir suffices.
target_include_directories(mlx INTERFACE ${MLX_SOURCE_DIR})
find_library(METAL_FRAMEWORK Metal)
find_library(FOUNDATION_FRAMEWORK Foundation)
find_library(QUARTZ_FRAMEWORK QuartzCore)
set_target_properties(
  mlx
  PROPERTIES INTERFACE_LINK_LIBRARIES
             "${METAL_FRAMEWORK};${FOUNDATION_FRAMEWORK};${QUARTZ_FRAMEWORK}"
)
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
  find_library(IOKIT_FRAMEWORK IOKit REQUIRED)
  target_link_libraries(mlx INTERFACE ${IOKIT_FRAMEWORK})
endif()

# -----------------------------------------------------------------------------
# MLX Backend library
# -----------------------------------------------------------------------------

# Op logging option (for debugging) - OFF by default for performance
option(ET_MLX_ENABLE_OP_LOGGING "Enable per-op logging in MLX delegate" OFF)

# Custom kernel execution - OFF by default for security. When enabled,
# MetalKernelNode can execute arbitrary Metal shader code embedded in .pte
# files. Only enable for trusted .pte sources.
option(ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION
       "Allow MetalKernelNode to execute custom Metal shaders from .pte files"
       ON
)

set(_mlx_backend__srcs
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/MLXLoader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/MLXBackend.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mlx_mutable_state.cpp
)

# Pinned attention kernel chains of the off-graph KV cache to build in: sources
# backends/mlx/helion/tools/generate_cache_kernels.py generated from Helion
# targets, relative to the ExecuTorch root. Each registers its chains when the
# backend loads, and they run on the chip they were pinned for
# (runtime/MLXCacheKernels.h).
set(ET_MLX_CACHE_KERNEL_SOURCES
    ""
    CACHE STRING "Generated cache kernel sources to build into the MLX backend"
)
foreach(_src IN LISTS ET_MLX_CACHE_KERNEL_SOURCES)
  get_filename_component(_src "${_src}" ABSOLUTE BASE_DIR "${EXECUTORCH_ROOT}")
  list(APPEND _mlx_backend__srcs "${_src}")
endforeach()

if(EXECUTORCH_MLX_SWIFTPM_RESOURCES)
  if(NOT APPLE)
    message(
      FATAL_ERROR "EXECUTORCH_MLX_SWIFTPM_RESOURCES requires an Apple target"
    )
  endif()
  enable_language(OBJCXX)
  list(APPEND _mlx_backend__srcs
       ${CMAKE_CURRENT_SOURCE_DIR}/runtime/SwiftPMMetallibPath.mm
  )
  set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/SwiftPMMetallibPath.mm
    PROPERTIES COMPILE_FLAGS "-fobjc-arc"
  )
endif()

# Build the delegate as a shared library for the wheel so a C++ consumer can
# link it, and keep it static everywhere else so no other build changes.
if(EXECUTORCH_BUILD_SHARED)
  set(_mlx_backend_library_type SHARED)
else()
  set(_mlx_backend_library_type STATIC)
endif()
add_library(mlxdelegate ${_mlx_backend_library_type} ${_mlx_backend__srcs})

# Ensure schema is generated before compiling
add_dependencies(mlxdelegate mlx_schema)

# mlx is an imported target, so a dependency on it would not order the build.
# Depend on mlx_external directly so libmlx.a exists before mlxdelegate links.
add_dependencies(mlxdelegate mlx_external)

# The Apple framework build reads each static library straight from the target
# output directory (it merges them without an install step), but libmlx.a is
# produced by the MLX sub-build in its own binary dir, not next to the delegate.
# Copy it beside libmlxdelegate.a after the delegate builds so the framework
# packaging finds it where it expects. Under the multi-config Xcode generator
# the Apple presets use, TARGET_FILE_DIR resolves to the per-config directory
# the packaging reads (<preset>/Release), which is what this relies on.
add_custom_command(
  TARGET mlxdelegate
  POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_mlx_static_lib}
          $<TARGET_FILE_DIR:mlxdelegate>/libmlx.a
  VERBATIM
)

# Add logging flag if enabled
if(ET_MLX_ENABLE_OP_LOGGING)
  target_compile_definitions(mlxdelegate PRIVATE ET_MLX_ENABLE_OP_LOGGING=1)
  message(STATUS "MLX delegate op logging ENABLED")
endif()

if(ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION)
  target_compile_definitions(
    mlxdelegate PRIVATE ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION
  )
  message(STATUS "MLX delegate custom kernel execution ENABLED")
endif()

target_include_directories(
  mlxdelegate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/runtime
)

# Link against MLX and executorch. mlx is an imported static lib (built by
# mlx_external) and is not re-exported, so a consumer of the static build must
# link mlx separately via the package config. The shared build bundles it
# instead, see below. extension_llm_cache carries the off-graph KV-cache
# registry the backend binds to in init(); it is defined under
# EXECUTORCH_BUILD_EXTENSION_LLM, which the mlx preset enables.
target_link_libraries(
  mlxdelegate PRIVATE mlx_schema extension_llm_cache $<BUILD_INTERFACE:mlx>
)
if(EXECUTORCH_MLX_SWIFTPM_RESOURCES)
  target_compile_definitions(
    mlxdelegate PRIVATE EXECUTORCH_MLX_SWIFTPM_RESOURCES
  )
endif()
if(EXECUTORCH_BUILD_SHARED)
  set_target_properties(
    mlxdelegate PROPERTIES OUTPUT_NAME executorch_backend_mlx
  )
  executorch_target_soname_policy(mlxdelegate)
  # mlx is built as a static archive, so bundle it inside this library instead
  # of making every consumer supply it. Written out rather than routed through
  # executorch_target_whole_archive() so the archive stays out of this target's
  # link interface: the imported target exists only while building, and naming
  # it anywhere a consumer can see would leave the installed export set
  # referring to a target that is not there. The BUILD_INTERFACE link above
  # already makes the archive a build prerequisite.
  target_link_options(
    mlxdelegate PRIVATE "SHELL:LINKER:-force_load,$<TARGET_FILE:mlx>"
  )
  target_link_libraries(mlxdelegate PRIVATE executorch_shared)
  # Ships beside the runtime in the wheel's lib/ directory.
  executorch_target_shipped_runtime_path(mlxdelegate)
else()
  target_link_libraries(mlxdelegate PRIVATE executorch_core)
endif()

executorch_target_link_options_shared_lib(mlxdelegate)
target_compile_options(mlxdelegate PRIVATE ${_common_compile_options})
# Core tensor headers carry pre-existing narrowing conversions that trip Xcode's
# -Wshorten-64-to-32 -Werror; suppress it here as XNNPACK and abseil already do.
target_compile_options(mlxdelegate PRIVATE -Wno-shorten-64-to-32)
# MLX headers use C++20 defaulted comparison operators while we build C++17.
# They normally arrive via -isystem from the imported mlx target, which
# suppresses the warning. But this backend also installs them for downstream
# consumers, and every -I is searched before any -isystem, so once an install
# has run they resolve out of ${CMAKE_INSTALL_PREFIX}/include instead and
# -Werror turns fatal. That is why an incremental rebuild used to need a
# cmake-out wipe: a clean tree has nothing installed yet.
target_compile_options(mlxdelegate PRIVATE -Wno-c++20-extensions)
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_link_options(mlxdelegate PRIVATE ${_mlx_sanitizer_link_options})
endif()

install(
  TARGETS mlxdelegate mlx_schema
  EXPORT ExecuTorchTargets
  DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

# Install mlx library for downstream consumers. mlx is an imported target (built
# by mlx_external), so install the static lib file directly rather than via
# install(TARGETS ...), which only accepts built targets.
install(FILES ${_mlx_static_lib} DESTINATION ${CMAKE_INSTALL_LIBDIR})

# Install mlx headers for downstream consumers that may need mlx types
install(
  DIRECTORY ${MLX_SOURCE_DIR}/mlx/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mlx
  FILES_MATCHING
  PATTERN "*.h"
)

# Install mlx.metallib (Metal GPU kernels) for runtime execution
#
# MLX searches for metallib in this order (see mlx/backend/metal/device.cpp): 1.
# {binary_dir}/mlx.metallib        - colocated with the .so/.dylib 2.
# {binary_dir}/Resources/mlx/      - Resources subdirectory 3. SwiftPM bundle -
# not applicable for us 4. {binary_dir}/Resources/default/  - Resources
# subdirectory 5. METAL_PATH (compile-time)        - hardcoded build path (won't
# exist)
#
# where {binary_dir} is determined at runtime via dladdr() on the library
# containing MLX code. When MLX is statically linked into _C.so, this is the
# directory containing _C.so.
#
# For the installed library, we put metallib in lib/ alongside libmlx.a. The
# metallib is produced in the mlx_external build tree (MLX_METAL_JIT=ON does not
# install it); _mlx_metallib points there.
install(FILES ${_mlx_metallib} DESTINATION ${CMAKE_INSTALL_LIBDIR})

# Cache the metallib path for pybindings to copy it next to _C.so. This enables
# editable installs to work correctly
set(MLX_METALLIB_PATH
    "${_mlx_metallib}"
    CACHE INTERNAL "Path to mlx.metallib for pybindings"
)

# Whether the Python extension is the image carrying MLX code, which is true
# only when the delegate is static and therefore absorbed into it. Packaging
# reads this to decide whether the metallib has to ship beside the extension: a
# shared delegate carries MLX itself and is served by the copy beside it
# instead.
if(EXECUTORCH_BUILD_SHARED)
  set(EXECUTORCH_MLX_METALLIB_IN_PYBINDINGS
      OFF
      CACHE INTERNAL "Ship mlx.metallib beside the Python extension"
  )
else()
  set(EXECUTORCH_MLX_METALLIB_IN_PYBINDINGS
      ON
      CACHE INTERNAL "Ship mlx.metallib beside the Python extension"
  )
endif()

# -----------------------------------------------------------------------------
# Tests (off by default; CI passes -DEXECUTORCH_BUILD_TESTS=ON)
# -----------------------------------------------------------------------------

if(EXECUTORCH_BUILD_TESTS)
  add_subdirectory(test)
endif()
