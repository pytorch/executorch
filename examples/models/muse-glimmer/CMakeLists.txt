# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.24)
project(muse_glimmer)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/lib")
  list(PREPEND CMAKE_BUILD_RPATH "$ENV{CONDA_PREFIX}/lib")
endif()

set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)

include(${EXECUTORCH_ROOT}/tools/cmake/Utils.cmake)

set(_common_include_directories ${EXECUTORCH_ROOT}/..)
set(_json_include ${EXECUTORCH_ROOT}/third-party/json/single_include)

# gflags
set(gflags_DIR ${EXECUTORCH_ROOT}/cmake-out/third-party/gflags)
find_package(gflags REQUIRED)
find_package(Threads REQUIRED)

# executorch
list(APPEND CMAKE_FIND_ROOT_PATH ${CMAKE_CURRENT_BINARY_DIR}/../../../..)
find_package(executorch CONFIG REQUIRED FIND_ROOT_PATH_BOTH)
executorch_target_link_options_shared_lib(executorch)

set(link_libraries executorch gflags)

# CPU ops (for host-side helpers not delegated to CUDA)
list(APPEND link_libraries optimized_native_cpu_ops_lib cpublas eigen_blas)
executorch_target_link_options_shared_lib(optimized_native_cpu_ops_lib)

# Extensions
list(
  APPEND
  link_libraries
  extension_llm_runner
  extension_module
  extension_data_loader
  extension_tensor
  extension_flat_tensor
)

# Backend: CUDA or MLX for every runner. The batching runner can also serve on
# the native ggml engine, from an installation with
# EXECUTORCH_BUILD_NATIVE_GGML. native_batching installs without ggml too, so
# the engine needs both.
if(TARGET native_batching AND TARGET native_ggml_engine)
  set(_native_ggml ON)
else()
  set(_native_ggml OFF)
endif()
if(EXECUTORCH_BUILD_CUDA)
  find_package(CUDAToolkit REQUIRED)
  list(APPEND link_libraries aoti_cuda_backend)
  executorch_target_link_options_shared_lib(aoti_cuda_backend)
  add_compile_definitions(EXECUTORCH_BUILD_CUDA)
elseif(TARGET mlxdelegate)
  # An installation can provide MLX without the caller setting this, which
  # executorch_target_copy_mlx_metallib needs to colocate mlx.metallib.
  set(EXECUTORCH_BUILD_MLX ON)
  list(APPEND link_libraries mlxdelegate mlx)
  executorch_target_link_options_shared_lib(mlxdelegate)
  add_compile_definitions(EXECUTORCH_BUILD_MLX)
elseif(NOT _native_ggml OR NOT (MUSE_GLIMMER_BUILD_BATCHING
                                OR MUSE_GLIMMER_BUILD_BATCHING_TESTS)
)
  message(
    FATAL_ERROR
      "Set EXECUTORCH_BUILD_CUDA=ON or EXECUTORCH_BUILD_MLX=ON, or use an ExecuTorch installation with EXECUTORCH_BUILD_NATIVE_GGML=ON and MUSE_GLIMMER_BUILD_BATCHING=ON"
  )
endif()
if(_native_ggml)
  add_compile_definitions(EXECUTORCH_BUILD_NATIVE)
  # Set by the installed ggml package when it loads its backends at runtime.
  if(GGML_BACKEND_DL)
    add_compile_definitions(GGML_BACKEND_DL)
  endif()
endif()

# Use a supplied or local stb checkout before fetching it. The resize header is
# under deprecated/ in the pinned revision.
if(NOT MUSE_GLIMMER_STB_INCLUDE_DIR
   AND EXISTS "${EXECUTORCH_ROOT}/third-party/stb/stb_image.h"
)
  set(MUSE_GLIMMER_STB_INCLUDE_DIR "${EXECUTORCH_ROOT}/third-party/stb")
endif()
if(MUSE_GLIMMER_STB_INCLUDE_DIR
   AND EXISTS "${MUSE_GLIMMER_STB_INCLUDE_DIR}/stb_image.h"
)
  message(
    STATUS "Using local stb headers from: ${MUSE_GLIMMER_STB_INCLUDE_DIR}"
  )
  list(APPEND _common_include_directories ${MUSE_GLIMMER_STB_INCLUDE_DIR}
       ${MUSE_GLIMMER_STB_INCLUDE_DIR}/deprecated
  )
else()
  include(FetchContent)
  FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG f0569113c93ad095470c54bf34a17b36646bbbb5
  )
  FetchContent_MakeAvailable(stb)
  list(APPEND _common_include_directories ${stb_SOURCE_DIR}
       ${stb_SOURCE_DIR}/deprecated
  )
endif()

# Tokenizer (tiktoken via pytorch/tokenizers)
list(APPEND link_libraries tokenizers::tokenizers)

# The other runners and the legacy worker run on CUDA or MLX.
if(EXECUTORCH_BUILD_CUDA OR TARGET mlxdelegate)
  add_executable(
    solo_runner runtime/runners/solo.cpp runtime/engine/muse_glimmer_engine.cpp
                runtime/engine/dflash_session.cpp
  )
  target_sources(
    solo_runner PRIVATE runtime/engine/muse_glimmer_vision_runtime.cpp
  )
  target_include_directories(
    solo_runner PUBLIC ${_common_include_directories} ${_json_include}
  )
  target_link_libraries(solo_runner PUBLIC ${link_libraries})

  # Export symbols required by the dynamically loaded AOTI CUDA blob.
  if(EXECUTORCH_BUILD_CUDA
     AND NOT APPLE
     AND NOT MSVC
  )
    target_link_options(solo_runner PRIVATE "LINKER:--export-dynamic")
  endif()

  add_executable(
    dflash_runner
    runtime/runners/dflash.cpp runtime/engine/muse_glimmer_engine.cpp
    runtime/engine/dflash_session.cpp
  )
  target_sources(
    dflash_runner PRIVATE runtime/engine/muse_glimmer_vision_runtime.cpp
  )
  target_include_directories(
    dflash_runner PUBLIC ${_common_include_directories} ${_json_include}
  )
  target_link_libraries(dflash_runner PUBLIC ${link_libraries})

  add_executable(dflash_timing_test tests/dflash_timing_test.cpp)
  target_include_directories(
    dflash_timing_test PUBLIC ${_common_include_directories}
  )

  # Worker used by the OpenAI-compatible serving harness.
  add_executable(
    muse_glimmer_worker
    runtime/runners/muse_glimmer_worker.cpp
    runtime/engine/muse_glimmer_engine.cpp runtime/engine/dflash_session.cpp
  )
  target_sources(
    muse_glimmer_worker PRIVATE runtime/engine/muse_glimmer_vision_runtime.cpp
  )
  target_include_directories(
    muse_glimmer_worker PUBLIC ${_common_include_directories} ${_json_include}
  )
  target_link_libraries(
    muse_glimmer_worker PUBLIC ${link_libraries} Threads::Threads
  )

  if(EXECUTORCH_BUILD_CUDA
     AND NOT APPLE
     AND NOT MSVC
  )
    target_link_options(dflash_runner PRIVATE "LINKER:--export-dynamic")
    target_link_options(muse_glimmer_worker PRIVATE "LINKER:--export-dynamic")
  endif()

  if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_link_options_gc_sections(solo_runner)
    target_link_options_gc_sections(dflash_runner)
    target_link_options_gc_sections(muse_glimmer_worker)
    if(NOT APPLE AND NOT MSVC)
      # CUDA AOTI blobs resolve symbols from the host executable.
      if(NOT EXECUTORCH_BUILD_CUDA)
        target_link_options(solo_runner PRIVATE "LINKER:-s")
        target_link_options(dflash_runner PRIVATE "LINKER:-s")
        target_link_options(muse_glimmer_worker PRIVATE "LINKER:-s")
      endif()
    endif()
  endif()

  if(TARGET mlxdelegate)
    executorch_target_copy_mlx_metallib(solo_runner)
    executorch_target_copy_mlx_metallib(dflash_runner)
    executorch_target_copy_mlx_metallib(muse_glimmer_worker)
  endif()
endif()

option(MUSE_GLIMMER_BUILD_RUNTIME_KV_PROBE "Build CUDA KV correctness probe"
       OFF
)
if(MUSE_GLIMMER_BUILD_RUNTIME_KV_PROBE)
  if(WIN32)
    message(FATAL_ERROR "Runtime KV probe requires POSIX file descriptors")
  endif()
  if(NOT EXECUTORCH_BUILD_CUDA)
    message(FATAL_ERROR "Runtime KV probe requires the CUDA batching executor")
  endif()
  if(NOT TARGET cuda_batching)
    message(FATAL_ERROR "Runtime KV probe requires the cuda_batching target")
  endif()
  add_executable(
    muse_glimmer_runtime_kv_probe tests/runtime_kv_columns_probe.cpp
  )
  target_include_directories(
    muse_glimmer_runtime_kv_probe PRIVATE ${_common_include_directories}
                                          ${_json_include}
  )
  target_link_libraries(
    muse_glimmer_runtime_kv_probe PRIVATE cuda_batching CUDA::cudart
                                          ${link_libraries}
  )
  if(NOT APPLE AND NOT MSVC)
    target_link_options(
      muse_glimmer_runtime_kv_probe PRIVATE "LINKER:--export-dynamic"
    )
  endif()
endif()

option(MUSE_GLIMMER_USE_FFMPEG "Decode MP4 with FFmpeg in the batching runner"
       OFF
)
option(MUSE_GLIMMER_BUILD_BATCHING
       "Build the batching runner and worker (MLX, CUDA or native)" OFF
)
option(MUSE_GLIMMER_BUILD_BATCHING_TESTS
       "Build preparation/materialization tests without the batching executor"
       OFF
)
option(MUSE_GLIMMER_BUILD_CI_SMOKE
       "Build the CI-only batching correctness workload" OFF
)
if(MUSE_GLIMMER_BUILD_CI_SMOKE AND NOT MUSE_GLIMMER_BUILD_BATCHING)
  message(FATAL_ERROR "CI smoke requires MUSE_GLIMMER_BUILD_BATCHING=ON")
endif()
if(MUSE_GLIMMER_BUILD_BATCHING OR MUSE_GLIMMER_BUILD_BATCHING_TESTS)
  if(EXECUTORCH_BUILD_CUDA)
    set(_batching_backend cuda)
  elseif(TARGET mlxdelegate)
    set(_batching_backend mlx)
  elseif(_native_ggml)
    set(_batching_backend native)
  else()
    message(
      FATAL_ERROR
        "Muse Glimmer batching targets require EXECUTORCH_BUILD_CUDA=ON, EXECUTORCH_BUILD_MLX=ON with an MLX-enabled ExecuTorch installation, or an installation with EXECUTORCH_BUILD_NATIVE_GGML=ON"
    )
  endif()
  foreach(_dependency extension_module extension_tensor tokenizers::tokenizers)
    if(NOT TARGET ${_dependency})
      message(
        FATAL_ERROR
          "Muse Glimmer batching preparation requires ${_dependency}; use an ExecuTorch installation with module, tensor and tokenizer support"
      )
    endif()
  endforeach()
  add_library(
    muse_glimmer_batching_preparation STATIC
    runtime/prompt_preparation.cpp runtime/embedding_materializer.cpp
    runtime/engine/muse_glimmer_vision_runtime.cpp
  )
  target_include_directories(
    muse_glimmer_batching_preparation PUBLIC ${_common_include_directories}
                                             ${_json_include}
  )
  target_link_libraries(
    muse_glimmer_batching_preparation PUBLIC extension_module extension_tensor
                                             tokenizers::tokenizers
  )
  if(MUSE_GLIMMER_USE_FFMPEG)
    find_path(FFMPEG_INCLUDE_DIR libavformat/avformat.h REQUIRED)
    target_sources(
      muse_glimmer_batching_preparation
      PRIVATE runtime/engine/muse_glimmer_video_ffmpeg.cpp
    )
    target_include_directories(
      muse_glimmer_batching_preparation PRIVATE ${FFMPEG_INCLUDE_DIR}
    )
    foreach(lib IN ITEMS avformat avcodec swscale avutil)
      find_library(FFMPEG_${lib}_LIBRARY NAMES ${lib} REQUIRED)
      target_link_libraries(
        muse_glimmer_batching_preparation PRIVATE ${FFMPEG_${lib}_LIBRARY}
      )
    endforeach()
  elseif(APPLE AND _batching_backend STREQUAL "mlx")
    enable_language(OBJCXX)
    target_sources(
      muse_glimmer_batching_preparation
      PRIVATE runtime/engine/muse_glimmer_video.mm
    )
    set_source_files_properties(
      runtime/engine/muse_glimmer_video.mm PROPERTIES COMPILE_FLAGS
                                                      "-fobjc-arc"
    )
    target_link_libraries(
      muse_glimmer_batching_preparation
      PUBLIC "-framework AVFoundation" "-framework CoreMedia"
             "-framework CoreVideo" "-framework Foundation"
    )
  endif()
  if(MUSE_GLIMMER_USE_FFMPEG OR (APPLE AND _batching_backend STREQUAL "mlx"))
    target_compile_definitions(
      muse_glimmer_batching_preparation PUBLIC MUSE_GLIMMER_VIDEO
    )
  endif()
  if(_batching_backend STREQUAL "cuda")
    # The vision runtime copies device-resident outputs back to the host.
    target_link_libraries(muse_glimmer_batching_preparation PUBLIC CUDA::cudart)
  endif()

  if(EXECUTORCH_BUILD_LLGUIDANCE)
    add_subdirectory(runtime/atem atem)
  endif()

  if(MUSE_GLIMMER_BUILD_BATCHING)
    if(_batching_backend STREQUAL "cuda")
      set(_batching_executor runtime/cuda_dflash_executor.cpp)
      set(_batching_backend_library cuda_batching)
    elseif(_batching_backend STREQUAL "mlx")
      set(_batching_executor runtime/mlx_executor.cpp)
      set(_batching_backend_library mlx)
    endif()
    # The factory offers the native engine wherever it is installed.
    if(_native_ggml)
      list(APPEND _batching_executor runtime/engine/native_vision_inputs.cpp
           runtime/engine/native_vision_encoder.cpp
           runtime/engine/native_vision_bridge.cpp
      )
      list(APPEND _batching_backend_library native_batching
           native_dflash_executor native_ggml_engine
      )
    endif()
    set(_batching_dependencies
        extension_llm_batching
        extension_llm_cache
        extension_llm_sampler
        extension_module
        extension_tensor
        extension_llm_serving
        ${_batching_backend_library}
    )
    foreach(_dependency IN ITEMS ${_batching_dependencies}
                                 extension_llm_batching_executor_utils
    )
      if(NOT TARGET ${_dependency})
        message(
          FATAL_ERROR
            "Muse Glimmer batching runtime on ${_batching_backend} requires ${_dependency}; install ExecuTorch with that backend, EXECUTORCH_BUILD_EXTENSION_LLM=ON and EXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON"
        )
      endif()
    endforeach()
    add_library(
      muse_glimmer_batching_runtime STATIC
      runtime/backend_factory.cpp ${_batching_executor}
      runtime/model_embeddings.cpp runtime/runners/batching_bootstrap.cpp
    )
    if(_native_ggml)
      target_compile_features(muse_glimmer_batching_runtime PRIVATE cxx_std_20)
    endif()
    target_link_libraries(
      muse_glimmer_batching_runtime
      PUBLIC muse_glimmer_batching_preparation ${_batching_dependencies}
             ${link_libraries} Threads::Threads
      PRIVATE extension_llm_batching_executor_utils
    )
    if(TARGET muse_glimmer_atem)
      target_link_libraries(
        muse_glimmer_batching_runtime PRIVATE muse_glimmer_atem
      )
      target_compile_definitions(
        muse_glimmer_batching_runtime PRIVATE EXECUTORCH_BUILD_LLGUIDANCE
      )
    endif()
    if(TARGET multiplexed_worker)
      set(_batching_transport multiplexed_worker)
    else()
      # Compile only the shared transport, without its example/test CMake tree.
      add_library(
        muse_glimmer_batching_transport STATIC
        ${EXECUTORCH_ROOT}/examples/llm_server/cpp/multiplexed_worker.cpp
      )
      target_include_directories(
        muse_glimmer_batching_transport PUBLIC ${EXECUTORCH_ROOT}/..
                                               ${_json_include}
      )
      target_link_libraries(
        muse_glimmer_batching_transport PUBLIC extension_llm_serving
                                               Threads::Threads
      )
      set(_batching_transport muse_glimmer_batching_transport)
    endif()
    # Protocol fixtures script the model's token IDs; output still passes
    # through the real provider, batching Runner, text renderer and transport.
    if(TARGET muse_glimmer_atem)
      add_executable(
        atem_scripted_http_worker EXCLUDE_FROM_ALL
        tests/atem_scripted_http_worker.cpp
      )
      target_link_libraries(
        atem_scripted_http_worker
        PRIVATE muse_glimmer_atem ${_batching_transport} extension_llm_batching
                tokenizers::tokenizers Threads::Threads
      )
    endif()
    add_executable(
      muse_glimmer_batching_runner
      runtime/runners/muse_glimmer_batching_runner.cpp
    )
    target_link_libraries(
      muse_glimmer_batching_runner PRIVATE muse_glimmer_batching_runtime
    )
    add_executable(
      muse_glimmer_batching_worker
      runtime/runners/muse_glimmer_batching_worker.cpp
    )
    target_link_libraries(
      muse_glimmer_batching_worker PRIVATE muse_glimmer_batching_runtime
                                           ${_batching_transport}
    )
    if(_batching_backend STREQUAL "cuda")
      if(NOT APPLE AND NOT MSVC)
        # CUDA AOTI blobs resolve symbols from the host executable.
        target_link_options(
          muse_glimmer_batching_runner PRIVATE "LINKER:--export-dynamic"
        )
        target_link_options(
          muse_glimmer_batching_worker PRIVATE "LINKER:--export-dynamic"
        )
      endif()
    elseif(_batching_backend STREQUAL "mlx")
      executorch_target_copy_mlx_metallib(muse_glimmer_batching_runner)
      executorch_target_copy_mlx_metallib(muse_glimmer_batching_worker)
    elseif(_batching_backend STREQUAL "native")
      # Installed beside ExecuTorch's runners and ggml's backend modules, which
      # the worker loads from its own directory.
      include(GNUInstallDirs)
      if(APPLE)
        set(_origin "@loader_path")
      else()
        set(_origin "$ORIGIN")
      endif()
      set_target_properties(
        muse_glimmer_batching_worker
        PROPERTIES INSTALL_RPATH "${_origin}/../${CMAKE_INSTALL_LIBDIR}"
      )
      install(TARGETS muse_glimmer_batching_worker
              RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
      )
    endif()
    if(MUSE_GLIMMER_BUILD_CI_SMOKE)
      add_executable(
        muse_glimmer_batching_smoke
        ${EXECUTORCH_ROOT}/.ci/scripts/muse_glimmer_batching_smoke.cpp
      )
      target_link_libraries(
        muse_glimmer_batching_smoke PRIVATE muse_glimmer_batching_runtime
      )
      if(_batching_backend STREQUAL "cuda")
        if(NOT APPLE AND NOT MSVC)
          target_link_options(
            muse_glimmer_batching_smoke PRIVATE "LINKER:--export-dynamic"
          )
        endif()
      elseif(_batching_backend STREQUAL "mlx")
        executorch_target_copy_mlx_metallib(muse_glimmer_batching_smoke)
      endif()
    endif()
  endif()

  if(MUSE_GLIMMER_BUILD_BATCHING_TESTS)
    if(NOT TARGET extension_llm_serving)
      message(FATAL_ERROR "MG batching tests require extension_llm_serving")
    endif()
    enable_testing()
    # Tokenizer include paths contain regex.h; keep GoogleTest and its users on
    # the same simple-regex ABI instead of the shadowed POSIX header.
    add_subdirectory(
      ${EXECUTORCH_ROOT}/third-party/googletest
      ${CMAKE_CURRENT_BINARY_DIR}/googletest EXCLUDE_FROM_ALL
    )
    target_compile_definitions(gtest PUBLIC GTEST_HAS_POSIX_RE=0)
    foreach(_test sampling categorical_sample row_sampling)
      add_executable(${_test}_test tests/${_test}_test.cpp)
      target_include_directories(
        ${_test}_test PRIVATE ${_common_include_directories}
      )
      target_link_libraries(
        ${_test}_test PRIVATE extension_tensor executorch GTest::gtest_main
      )
      add_test(NAME muse_glimmer_${_test} COMMAND ${_test}_test)
    endforeach()
    add_executable(muse_glimmer_batching_test tests/batching_runtime_test.cpp)
    if(MUSE_GLIMMER_USE_FFMPEG)
      target_compile_definitions(
        muse_glimmer_batching_test PRIVATE MUSE_GLIMMER_FFMPEG
      )
    elseif(APPLE AND _batching_backend STREQUAL "mlx")
      target_compile_definitions(
        muse_glimmer_batching_test PRIVATE MUSE_GLIMMER_AVFOUNDATION
      )
    endif()
    target_link_libraries(
      muse_glimmer_batching_test PRIVATE muse_glimmer_batching_preparation
                                         extension_llm_serving Threads::Threads
    )
    add_test(NAME muse_glimmer_batching COMMAND muse_glimmer_batching_test)
    add_executable(
      muse_glimmer_vision_pos_emb_test tests/vision_pos_emb_parity_test.cpp
    )
    target_link_libraries(
      muse_glimmer_vision_pos_emb_test PRIVATE muse_glimmer_batching_preparation
                                               GTest::gtest_main
    )
    add_test(NAME muse_glimmer_vision_pos_emb
             COMMAND muse_glimmer_vision_pos_emb_test
    )
    if(_native_ggml)
      add_executable(
        muse_glimmer_native_vision_inputs_test
        tests/test_native_vision_inputs.cpp
        runtime/engine/native_vision_inputs.cpp
      )
      target_link_libraries(
        muse_glimmer_native_vision_inputs_test
        PRIVATE muse_glimmer_batching_preparation GTest::gtest_main
      )
      add_test(NAME muse_glimmer_native_vision_inputs
               COMMAND muse_glimmer_native_vision_inputs_test
      )
      # The encoder and bridge tests write their vision packages with
      # TestProgram.h, which includes the native graph schema header an
      # ExecuTorch build generates under backends/native/runtime/include.
      set(MUSE_GLIMMER_NATIVE_SCHEMA_INCLUDE_DIR
          ""
          CACHE
            PATH
            "The ExecuTorch build's backends/native/runtime/include directory"
      )
      if(MUSE_GLIMMER_NATIVE_SCHEMA_INCLUDE_DIR
         AND TARGET muse_glimmer_batching_runtime
      )
        foreach(_vision_test native_vision_encoder native_vision_bridge)
          add_executable(
            muse_glimmer_${_vision_test}_test tests/${_vision_test}_test.cpp
          )
          target_include_directories(
            muse_glimmer_${_vision_test}_test
            PRIVATE ${MUSE_GLIMMER_NATIVE_SCHEMA_INCLUDE_DIR}
                    ${EXECUTORCH_ROOT}/third-party/flatbuffers/include
          )
          target_link_libraries(
            muse_glimmer_${_vision_test}_test
            PRIVATE muse_glimmer_batching_runtime GTest::gtest_main
          )
          add_test(NAME muse_glimmer_${_vision_test}
                   COMMAND muse_glimmer_${_vision_test}_test
          )
        endforeach()
      endif()
    endif()
    if(MUSE_GLIMMER_BUILD_BATCHING AND _batching_backend STREQUAL "mlx")
      add_executable(
        muse_glimmer_mlx_dflash_test tests/mlx_dflash_native_test.cpp
      )
      target_link_libraries(
        muse_glimmer_mlx_dflash_test PRIVATE muse_glimmer_batching_runtime
      )
      executorch_target_copy_mlx_metallib(muse_glimmer_mlx_dflash_test)
      set(MUSE_GLIMMER_MLX_TEST_FIXTURES
          ""
          CACHE PATH "Directory containing exported MLX DFlash test fixtures"
      )
      if(MUSE_GLIMMER_MLX_TEST_FIXTURES)
        add_test(NAME muse_glimmer_mlx_dflash
                 COMMAND muse_glimmer_mlx_dflash_test
                         ${MUSE_GLIMMER_MLX_TEST_FIXTURES}
        )
      endif()
    endif()
    if(MUSE_GLIMMER_BUILD_BATCHING AND _batching_backend STREQUAL "cuda")
      add_executable(
        muse_glimmer_cuda_dflash_test tests/cuda_dflash_executor_test.cpp
                                      tests/cuda_dflash_native_test.cpp
      )
      target_link_libraries(
        muse_glimmer_cuda_dflash_test PRIVATE muse_glimmer_batching_runtime
                                              GTest::gtest_main
      )
      if(NOT APPLE AND NOT MSVC)
        target_link_options(
          muse_glimmer_cuda_dflash_test PRIVATE "LINKER:--export-dynamic"
        )
      endif()
      add_test(NAME muse_glimmer_cuda_dflash
               COMMAND muse_glimmer_cuda_dflash_test
      )
    endif()
  endif()
endif()
