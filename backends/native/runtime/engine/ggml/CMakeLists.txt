# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set(_native_llama_cpp_dir
    ${EXECUTORCH_ROOT}/backends/native/third-party/llama.cpp
)
if(NOT EXISTS "${_native_llama_cpp_dir}/ggml/CMakeLists.txt"
   OR NOT EXISTS "${_native_llama_cpp_dir}/LICENSE"
)
  message(
    FATAL_ERROR
      "llama.cpp submodule is not initialized. Run: git submodule update --init backends/native/third-party/llama.cpp"
  )
endif()

if(NOT DEFINED BUILD_SHARED_LIBS)
  set(BUILD_SHARED_LIBS OFF)
endif()
if(GGML_BACKEND_DL)
  set(NATIVE_GGML_BACKEND_DIR
      ${CMAKE_CURRENT_BINARY_DIR}/ggml/backends
      CACHE INTERNAL "Directory of the ggml backend modules"
  )
endif()
# ggml defaults CUDA graphs off unless built by llama.cpp; decode replays one
# graph per token, and launching its kernels one by one costs ~2 ms per step.
if(NOT DEFINED GGML_CUDA_GRAPHS)
  set(GGML_CUDA_GRAPHS_DEFAULT ON)
endif()
# The engine runs each host on one GPU, and ggml uses NCCL only to reduce across
# GPUs.
if(NOT DEFINED GGML_CUDA_NCCL)
  set(GGML_CUDA_NCCL OFF)
endif()
# The CUDA and HIP flash-attention K/V pairs to compile, the same pairs the Buck
# build compiles: ggml's default lacks q4_1-q4_1, which flash attention needs to
# read Q4_1 KV storage. A build directory configured with ggml's default takes
# this list; any other list given stays.
set(_native_ggml_fa_quants
    "q4_0-q4_0;q4_1-q4_1;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3"
)
if(NOT DEFINED GGML_CUDA_FA_QUANTS
   OR GGML_CUDA_FA_QUANTS STREQUAL
      "q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3"
)
  set(GGML_CUDA_FA_QUANTS
      "${_native_ggml_fa_quants}"
      CACHE STRING "ggml: FlashAttention K-V type combinations to compile"
            FORCE
  )
endif()
# ggml builds backend modules only as shared libraries; they and ggml's own
# libraries are shared, and the modules are collected in one directory, also
# under multi-config generators, which the tests run in; other binaries take its
# path as --backend_dir. The function's scope keeps those settings to ggml's
# directory, so ExecuTorch's libraries and the caller's output directories stay
# as configured.
function(native_add_ggml)
  if(GGML_BACKEND_DL)
    set(BUILD_SHARED_LIBS ON)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${NATIVE_GGML_BACKEND_DIR})
    foreach(_config ${CMAKE_CONFIGURATION_TYPES})
      string(TOUPPER ${_config} _config)
      set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${_config} ${NATIVE_GGML_BACKEND_DIR})
      set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${_config} ${NATIVE_GGML_BACKEND_DIR})
    endforeach()
  endif()
  add_subdirectory(
    ${_native_llama_cpp_dir}/ggml ${CMAKE_CURRENT_BINARY_DIR}/ggml
  )
endfunction()
native_add_ggml()
if(NOT GGML_CPU)
  message(FATAL_ERROR "The native GGML engine requires GGML_CPU=ON")
endif()

add_library(executorch_ggml INTERFACE IMPORTED)
target_link_libraries(executorch_ggml INTERFACE ggml)

add_library(
  native_ggml_engine
  GgmlCache.cpp
  GgmlEngine.cpp
  GgmlExecutor.cpp
  GgmlGraphBuilder.cpp
  GgmlHostInts.cpp
  GgmlLowerAttention.cpp
  GgmlLowerConv.cpp
  GgmlLowerElementwise.cpp
  GgmlLowerLinear.cpp
  GgmlLowerResize.cpp
  GgmlLowerShape.cpp
  GgmlTypes.cpp
)
add_library(executorch::native_ggml_engine ALIAS native_ggml_engine)
target_link_libraries(
  native_ggml_engine
  PUBLIC native_engine
  PRIVATE executorch_ggml extension_llm_cache
)
if(GGML_BACKEND_DL)
  target_link_libraries(native_ggml_engine PRIVATE ${CMAKE_DL_LIBS})
endif()
target_compile_options(
  native_ggml_engine PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
                             $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
)

install(
  TARGETS native_ggml_engine
  EXPORT ExecuTorchTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(
  FILES GgmlEngine.h GgmlBackendReportJson.h
  DESTINATION
    ${CMAKE_INSTALL_INCLUDEDIR}/executorch/backends/native/runtime/engine/ggml
)
install(FILES ${_native_llama_cpp_dir}/LICENSE
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/executorch/ggml
)
