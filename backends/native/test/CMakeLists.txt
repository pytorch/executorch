# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

add_executable(
  native_runtime_test
  ../runtime/api/test/ApiTypesTest.cpp
  ../runtime/deserialize/test/ReaderBoundsTest.cpp
  ../runtime/deserialize/test/ValidationTest.cpp
  ../runtime/test/AnnotationsTest.cpp
  ../runtime/test/MethodMetaTest.cpp
  ../runtime/test/ProgramVersionTest.cpp
  runtime/deserialize/test_samples.cpp
  runtime/graph/test_aliases.cpp
  runtime/graph/test_graph.cpp
  runtime/graph/test_graph_utils.cpp
  runtime/graph/test_memory_planning.cpp
  runtime/graph/test_tensor_meta.cpp
)
target_link_libraries(
  native_runtime_test PRIVATE native_api native_graph_schema
                              nlohmann_json::nlohmann_json GTest::gtest_main
)
add_dependencies(native_runtime_test native_graph_schema_gen)
add_test(NAME native_runtime_test COMMAND native_runtime_test)
target_compile_options(
  native_runtime_test PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
                              $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
)

# The native row adapter has no engine or model dependency.
add_executable(native_sampling_test llm/batching/test_sampling.cpp)
target_include_directories(native_sampling_test PRIVATE ${EXECUTORCH_ROOT}/..)
target_link_libraries(native_sampling_test PRIVATE GTest::gtest_main)
target_compile_options(
  native_sampling_test PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
                               $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
)
add_test(NAME native_sampling_test COMMAND native_sampling_test)

# Judges an engine's outputs against a package's golden and precise samples.
add_library(native_output_check STATIC samples/OutputCheck.cpp)
target_link_libraries(native_output_check PUBLIC native_package)
add_executable(native_output_check_test samples/test_output_check.cpp)
target_link_libraries(
  native_output_check_test PRIVATE native_output_check GTest::gtest_main
)
add_test(NAME native_output_check_test COMMAND native_output_check_test)
foreach(target native_output_check native_output_check_test)
  target_compile_options(
    ${target} PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
                      $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
endforeach()

# Op packages with bundled samples, one per op and quantization scheme. The
# environment pins the eager kernels' ISA and threads, so the golden is the same
# on any x86 host with AVX2. Other hosts can differ.
set(_native_op_samples ${CMAKE_CURRENT_BINARY_DIR}/op_samples)
file(GLOB_RECURSE _native_op_samples_srcs CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/samples/*.py
     ${EXECUTORCH_ROOT}/backends/cadence/utils/FACTO/facto/*.py
)
add_custom_command(
  OUTPUT ${_native_op_samples}.stamp
  COMMAND
    ${CMAKE_COMMAND} -E env MKL_CBWR=COMPATIBLE ONEDNN_MAX_CPU_ISA=AVX2
    ATEN_CPU_CAPABILITY=avx2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    "PYTHONPATH=${EXECUTORCH_ROOT}/src:${EXECUTORCH_ROOT}/backends/cadence/utils/FACTO"
    FLATC_EXECUTABLE=$<TARGET_FILE:flatc> ${PYTHON_EXECUTABLE} -m
    executorch.backends.native.test.samples.generate --out ${_native_op_samples}
  COMMAND ${CMAKE_COMMAND} -E touch ${_native_op_samples}.stamp
  DEPENDS flatc
          ${_native_op_samples_srcs}
          ${EXECUTORCH_ROOT}/backends/test/suite/operators/test_elu.py
          ${EXECUTORCH_ROOT}/backends/test/suite/operators/test_embedding.py
          ${EXECUTORCH_ROOT}/backends/test/suite/operators/test_gelu.py
          ${EXECUTORCH_ROOT}/backends/test/suite/operators/test_linear.py
  VERBATIM
)
add_custom_target(native_op_samples DEPENDS ${_native_op_samples}.stamp)

if(EXECUTORCH_BUILD_NATIVE_GGML
   OR EXECUTORCH_BUILD_NATIVE_VULKAN
   OR EXECUTORCH_BUILD_NATIVE_CPU
)
  if(NOT TARGET gflags AND NOT TARGET gflags::gflags)
    find_package(gflags REQUIRED)
  endif()
  if(TARGET gflags::gflags)
    set(_native_test_gflags gflags::gflags)
  else()
    set(_native_test_gflags gflags)
  endif()

  # A gtest main judging the engine whose host a test links on the bundled
  # samples of the packages it names; engine tests set its flags.
  add_library(native_sample_test_main OBJECT samples/sample_test_main.cpp)
  target_link_libraries(
    native_sample_test_main
    PUBLIC native_output_check native_runtime native_package native_engine
           ${_native_test_gflags} GTest::gtest
  )
  target_compile_options(
    native_sample_test_main
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
endif()

if(EXECUTORCH_BUILD_NATIVE_VULKAN)
  add_executable(
    native_vulkan_engine_test
    runtime/vulkan/test_vulkan_attention.cpp
    runtime/vulkan/test_vulkan_engine.cpp
    runtime/vulkan/test_vulkan_prepack.cpp
    runtime/vulkan/test_vulkan_rope.cpp
    runtime/vulkan/test_vulkan_state.cpp
    runtime/vulkan/test_vulkan_views.cpp
    runtime/vulkan/test_vulkan_weights.cpp
  )
  target_link_libraries(
    native_vulkan_engine_test PRIVATE native_vulkan_engine native_graph_schema
                                      vulkan_graph_runtime GTest::gtest_main
  )
  add_test(NAME native_vulkan_engine_test
           COMMAND native_vulkan_engine_test
                   --gtest_filter=-VulkanStateWritebackTest.*
  )
  add_test(NAME native_vulkan_engine_test_writeback
           COMMAND native_vulkan_engine_test
                   --gtest_filter=VulkanStateWritebackTest.*
  )
  target_compile_options(
    native_vulkan_engine_test
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )

  add_executable(
    native_vulkan_passes_test
    runtime/vulkan/test_flatten_linear_batch.cpp
    runtime/vulkan/test_fuse_quantized_embedding.cpp
    runtime/vulkan/test_fuse_quantized_linear.cpp
    runtime/vulkan/test_insert_prepack.cpp
    runtime/vulkan/test_lower_hf_attention.cpp
    runtime/vulkan/test_lower_rms_norm.cpp
    runtime/vulkan/test_lower_sdpa.cpp
    runtime/vulkan/test_materialize_view_copies.cpp
    runtime/vulkan/test_normalize_dims.cpp
    runtime/vulkan/test_vulkan_constant_materialization_tracker.cpp
    ../runtime/vulkan/VulkanConstantMaterializationTracker.cpp
  )
  target_link_libraries(
    native_vulkan_passes_test PRIVATE native_vulkan_passes GTest::gtest_main
  )
  add_test(NAME native_vulkan_passes_test COMMAND native_vulkan_passes_test)
  target_compile_options(
    native_vulkan_passes_test
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )

  add_executable(native_vulkan_sample_test runtime/vulkan/vulkan_ptn_runner.cpp)
  target_link_libraries(
    native_vulkan_sample_test PRIVATE native_sample_test_main
                                      native_vulkan_engine
  )
  add_dependencies(native_vulkan_sample_test native_op_samples)
  add_test(NAME native_vulkan_sample_test
           COMMAND native_vulkan_sample_test --packages=${_native_op_samples}
  )
  # TODO: Enable once every case passes.
  set_tests_properties(native_vulkan_sample_test PROPERTIES DISABLED TRUE)
  target_compile_options(
    native_vulkan_sample_test
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
endif()

if(EXECUTORCH_BUILD_NATIVE_GGML)
  # ggml's output directories stay in its own scope: a target the engine's
  # directory defines after ggml keeps the per-configuration output directories
  # its caller set.
  foreach(_config ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER ${_config} _config)
    foreach(_kind LIBRARY RUNTIME)
      get_target_property(
        _native_dir native_ggml_engine ${_kind}_OUTPUT_DIRECTORY_${_config}
      )
      if(NOT _native_dir)
        set(_native_dir "")
      endif()
      if(NOT _native_dir STREQUAL
         "${CMAKE_${_kind}_OUTPUT_DIRECTORY_${_config}}"
      )
        message(
          FATAL_ERROR
            "native_ggml_engine's ${_kind}_OUTPUT_DIRECTORY_${_config} is "
            "'${_native_dir}', not the configured "
            "'${CMAKE_${_kind}_OUTPUT_DIRECTORY_${_config}}'"
        )
      endif()
    endforeach()
  endforeach()
  # With GGML_BACKEND_DIR, an empty backend_dir loads the modules installed
  # there instead of those built beside the tests.
  if(GGML_BACKEND_DIR)
    message(
      FATAL_ERROR
        "The native ggml tests load the backend modules built beside them; "
        "configure EXECUTORCH_BUILD_TESTS without GGML_BACKEND_DIR"
    )
  endif()
  add_executable(
    native_ggml_engine_test
    runtime/ggml/test_ggml_engine.cpp runtime/ggml/test_ggml_precision.cpp
    ${EXECUTORCH_ROOT}/backends/native/runtime/engine/ggml/GgmlEngineFlags.cpp
  )
  target_link_libraries(
    native_ggml_engine_test
    PRIVATE native_ggml_engine native_graph_schema ggml extension_llm_cache
            ${_native_test_gflags} GTest::gtest_main
  )
  add_dependencies(native_ggml_engine_test native_graph_schema_gen)
  add_test(NAME native_ggml_engine_test COMMAND native_ggml_engine_test)
  target_compile_options(
    native_ggml_engine_test
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
  # Stand-ins for broken backend modules, for the tests of why one does not
  # load. PTN_TEST_MODULE_<X> picks a stand-in's code in its source;
  # PTN_GGML_TEST_MODULE_<X> gives the engine test the built stand-in's path.
  if(GGML_BACKEND_DL AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(_module UNRESOLVED SCORED_ONLY NO_DEVICE)
      string(TOLOWER ${_module} _name)
      add_library(
        native_ggml_test_module_${_name} MODULE
        runtime/ggml/test_backend_module.cpp
      )
      target_compile_definitions(
        native_ggml_test_module_${_name} PRIVATE PTN_TEST_MODULE_${_module}
      )
      target_compile_definitions(
        native_ggml_engine_test
        PRIVATE
          PTN_GGML_TEST_MODULE_${_module}="$<TARGET_FILE:native_ggml_test_module_${_name}>"
      )
      add_dependencies(native_ggml_engine_test native_ggml_test_module_${_name})
    endforeach()
    target_link_options(
      native_ggml_test_module_unresolved PRIVATE
      -Wl,--unresolved-symbols=ignore-all
    )
    # The no-device stand-in fills in ggml's private backend registry struct.
    target_include_directories(
      native_ggml_test_module_no_device
      PRIVATE ${EXECUTORCH_ROOT}/backends/native/third-party/llama.cpp/ggml/src
    )
    target_link_libraries(native_ggml_test_module_no_device PRIVATE ggml-base)
  endif()

  # The engine contract (runtime/engine) on ggml's CPU backend.
  add_executable(
    native_ggml_engine_contract_test runtime/engine/test_engine_contract.cpp
                                     runtime/ggml/ggml_contract_engine.cpp
  )
  target_link_libraries(
    native_ggml_engine_contract_test
    PRIVATE native_ggml_engine native_graph_schema ggml GTest::gtest_main
  )
  add_dependencies(native_ggml_engine_contract_test native_graph_schema_gen)
  add_test(NAME native_ggml_engine_contract_test
           COMMAND native_ggml_engine_contract_test
  )
  target_compile_options(
    native_ggml_engine_contract_test
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )

  if(TARGET native_batching)
    # Skips unless ET_NATIVE_BATCHING_PTN and ET_NATIVE_BATCHING_MULTIMODAL_PTN
    # name the outputs of llm/batching/export_toy_llm.py, the second run with
    # --multimodal.
    add_executable(native_batching_test llm/batching/test_native_executor.cpp)
    target_link_libraries(
      native_batching_test
      PRIVATE native_batching native_ggml_engine native_graph_schema
              extension_llm_cache GTest::gtest_main
    )
    add_dependencies(native_batching_test native_graph_schema_gen)
    add_test(NAME native_batching_test COMMAND native_batching_test)
    target_compile_options(
      native_batching_test
      PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
              $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
    )
  endif()

  if(TARGET native_dflash_executor)
    # ET_NATIVE_DFLASH_FIXTURES names the output of export_dflash_fixtures.py.
    add_executable(
      native_dflash_test llm/dflash/test_native_dflash_executor.cpp
                         llm/dflash/test_native_dflash_drafter.cpp
    )
    target_link_libraries(
      native_dflash_test PRIVATE native_dflash_executor native_ggml_engine
                                 GTest::gtest_main
    )
    target_compile_options(
      native_dflash_test PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
                                 $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
    )
    add_test(NAME native_dflash_test COMMAND native_dflash_test)
  endif()

  # The engine's tests of default behavior on ggml's GPU backend, when one is
  # built (CUDA or HIP).
  if(TARGET ggml-cuda OR TARGET ggml-hip)
    add_executable(
      native_ggml_engine_gpu_test runtime/ggml/test_ggml_engine.cpp
    )
    target_compile_definitions(
      native_ggml_engine_gpu_test PRIVATE PTN_GGML_TEST_DEVICE_GPU
    )
    target_link_libraries(
      native_ggml_engine_gpu_test
      PRIVATE native_ggml_engine native_graph_schema ggml extension_llm_cache
              GTest::gtest_main
    )
    add_dependencies(native_ggml_engine_gpu_test native_graph_schema_gen)
    add_test(NAME native_ggml_engine_gpu_test
             COMMAND native_ggml_engine_gpu_test
                     --gtest_filter=GgmlEngineGpuTest.*
    )
    target_compile_options(
      native_ggml_engine_gpu_test
      PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
              $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
    )

    # The engine contract on the first GPU of ggml's GPU backend.
    add_executable(
      native_ggml_engine_contract_gpu_test
      runtime/engine/test_engine_contract.cpp
      runtime/ggml/ggml_contract_engine.cpp
    )
    target_compile_definitions(
      native_ggml_engine_contract_gpu_test PRIVATE PTN_GGML_TEST_DEVICE_GPU
    )
    target_link_libraries(
      native_ggml_engine_contract_gpu_test
      PRIVATE native_ggml_engine native_graph_schema ggml GTest::gtest_main
    )
    add_dependencies(
      native_ggml_engine_contract_gpu_test native_graph_schema_gen
    )
    add_test(NAME native_ggml_engine_contract_gpu_test
             COMMAND native_ggml_engine_contract_gpu_test
    )
    target_compile_options(
      native_ggml_engine_contract_gpu_test
      PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
              $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
    )
  endif()

  add_executable(
    native_ggml_sample_test
    runtime/ggml/ggml_ptn_runner.cpp
    ${EXECUTORCH_ROOT}/backends/native/runtime/engine/ggml/GgmlEngineFlags.cpp
  )
  target_link_libraries(
    native_ggml_sample_test PRIVATE native_sample_test_main native_ggml_engine
                                    ${_native_test_gflags}
  )
  add_dependencies(native_ggml_sample_test native_op_samples)
  add_test(NAME native_ggml_sample_test
           COMMAND native_ggml_sample_test --packages=${_native_op_samples}
                   --device=cpu --dequantize_weight_only_for_testing
  )
  # TODO: Enable once every case passes.
  set_tests_properties(native_ggml_sample_test PROPERTIES DISABLED TRUE)

  # Runs one method of a PTN on input files; the image encoder tests run it as
  # GGML_VISION_PTN_RUNNER.
  add_executable(
    native_ggml_ptn_runner
    runtime/ptn_runner_main.cpp runtime/ggml/ggml_ptn_runner.cpp
    ${EXECUTORCH_ROOT}/backends/native/runtime/engine/ggml/GgmlEngineFlags.cpp
  )
  target_link_libraries(
    native_ggml_ptn_runner PRIVATE native_runtime native_package native_engine
                                   native_ggml_engine ${_native_test_gflags}
  )
  target_compile_options(
    native_ggml_ptn_runner
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
  # native_ggml_sample_test_act_quant lets ggml quantize the activations of
  # weight-only quantized linears, judged against golden-int8_act.
  # native_ggml_sample_test_no_linear judges the other ops without it, except
  # their quantized_* cases, which quantize through an nn.Linear. Both leave out
  # the elu with alpha 0.5 that ggml rejects, and the samples that match eager
  # only with a testing option (runtime/ggml/BUCK). Gated DeltaNet layers on
  # transformers' ATen rule, which ggml does not run (see runtime/ggml/BUCK).
  # golden-int8_act doesn't model ggml's Q4_1 activation sums, which Gemma 4's
  # GELU-tanh experts turn into a bias at Q4_1's tiny sample scales (see
  # runtime/ggml/BUCK).
  set(_native_exact_only
      topk_*.nan_and_inf_*
      topk_float.top1_ties*
      topk_float.top1_vocab_ties_*
      topk_float.dynamic_top1_*_ties_*
      gelu_float.dynamic_tokens_tanh_f32
      gelu_float.gelu_f32_tanh_approximation_0_f32
      gelu_float.gelu_f32_tanh_boundary_values_0_f32
      gelu_float.tanh_f32
      gelu_float.tanh_wide_f32
      moe_float.quantized_gemma4_block_f32
      sdpa_float.causal_decode_d128_f32
      sdpa_float.causal_decode_d256_f32
      sdpa_float.causal_decode_d512_f32
      sdpa_float.causal_decode_d64_f32
      sdpa_float.causal_decode_gqa8_f32
      sdpa_float.causal_prefill_d128_f32
      sdpa_float.causal_prefill_d256_f32
      sdpa_float.causal_prefill_d512_f32
      sdpa_float.causal_prefill_d64_f32
      sdpa_float.causal_prefill_gqa1_f32
      sdpa_float.causal_prefill_gqa4_f32
      sdpa_float.causal_prefill_repeat_kv_f32
      sdpa_float.dynamic_kv_cache_causal_f32
      sdpa_float.dynamic_kv_cache_gemma_global_f32
      sdpa_float.dynamic_kv_cache_sliding_f32
      sdpa_float.dynamic_tokens_f32
      sdpa_float.gemma_global_decode_256_keys_f32
      sdpa_float.gemma_global_decode_f32
      sdpa_float.gemma_global_prefill_f32
      sdpa_float.gemma_sliding_decode_f32
      sdpa_float.shared_masks_decode_f32
      sdpa_float.shared_masks_prefill_f32
      sdpa_float.sliding_decode_f32
      sdpa_float.sliding_prefill_f32
      sdpa_grouped_float.gqa6_d256_decode_f32
      sdpa_grouped_float.gqa6_d256_prefill_f32
  )
  list(JOIN _native_exact_only ":" _native_exact_filter)
  add_test(
    NAME native_ggml_sample_test_act_quant
    COMMAND
      native_ggml_sample_test --packages=${_native_op_samples} --device=cpu
      --gtest_filter=-elu_float.elu_f32_alpha_*:moe_gguf_q4_1.quantized_gemma4_block_f32:gdn_*.recurrent_*:gdn_*.quantized_layer_decode*:${_native_exact_filter}
  )
  add_test(
    NAME native_ggml_sample_test_no_linear
    COMMAND
      native_ggml_sample_test --packages=${_native_op_samples} --device=cpu
      --dequantize_weight_only_for_testing
      --gtest_filter=-linear_*:*.quantized_*:elu_float.elu_f32_alpha_*:gdn_*.recurrent_*:${_native_exact_filter}
  )
  if(GGML_BACKEND_DL)
    # Beside the backend modules, which an empty backend_dir loads, as an
    # installed binary is.
    set(_native_ggml_host_tests
        native_ggml_engine_test native_ggml_engine_contract_test
        native_ggml_sample_test
    )
    if(TARGET native_batching)
      list(APPEND _native_ggml_host_tests native_batching_test)
    endif()
    set_target_properties(
      ${_native_ggml_host_tests} PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                            $<1:${NATIVE_GGML_BACKEND_DIR}>
    )
  endif()
  target_compile_options(
    native_ggml_sample_test
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
endif()

if(TARGET native_runner_utils)
  add_executable(
    native_runner_utils_test ../examples/runner_utils/test_runner_utils.cpp
  )
  target_link_libraries(
    native_runner_utils_test PRIVATE native_runner_utils GTest::gtest_main
  )
  add_test(NAME native_runner_utils_test COMMAND native_runner_utils_test)
  target_compile_options(
    native_runner_utils_test
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
endif()

if(TARGET native_llm_runner_utils)
  add_executable(
    native_llm_runner_utils_test
    ../examples/hf_llm/runtime/LlmRunnerUtilsTest.cpp
  )
  target_link_libraries(
    native_llm_runner_utils_test PRIVATE native_llm_runner_utils
                                         GTest::gtest_main
  )
  add_test(NAME native_llm_runner_utils_test
           COMMAND native_llm_runner_utils_test
  )
  target_compile_options(
    native_llm_runner_utils_test
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
endif()

if(EXECUTORCH_BUILD_NATIVE_CPU)
  add_executable(native_cpu_engine_test runtime/cpu/test_cpu_engine.cpp)
  target_link_libraries(
    native_cpu_engine_test
    PRIVATE native_cpu_engine cpu_reference extension_threadpool native_api
            native_graph_schema GTest::gtest_main
  )
  add_dependencies(native_cpu_engine_test native_graph_schema_gen)
  add_test(NAME native_cpu_engine_test COMMAND native_cpu_engine_test)
  target_compile_options(
    native_cpu_engine_test
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )

  add_executable(native_cpu_sample_test runtime/cpu/cpu_ptn_runner.cpp)
  target_link_libraries(
    native_cpu_sample_test PRIVATE native_sample_test_main native_cpu_engine
  )
  add_dependencies(native_cpu_sample_test native_op_samples)
  add_test(NAME native_cpu_sample_test COMMAND native_cpu_sample_test
                                               --packages=${_native_op_samples}
  )
  # TODO: Enable once the CPU engine runs quantized and dynamic-shape methods.
  set_tests_properties(native_cpu_sample_test PROPERTIES DISABLED TRUE)
  # Float samples the CPU engine cannot run yet, by gap. Each entry is a known
  # CPU-engine gap; remove it once the engine runs it. runtime/cpu/targets.bzl
  # keeps the same list.
  set(_native_cpu_engine_gaps
      # No linked CPU provider accepts aten.matmul.default with these batch
      # shapes.
      matmul_float.filterbank_singleton_batch_bf16
      matmul_float.filterbank_singleton_batch_f16
      matmul_float.filterbank_singleton_batch_f32
      matmul_float.matmul_leading_singletons_bf16
      matmul_float.matmul_leading_singletons_f16
      matmul_float.matmul_leading_singletons_f32
      # CPU engine: topk runtime error 33.
      topk_float.all_bf16
      topk_float.all_f16
      topk_float.all_f32
      topk_float.nan_and_inf_largest_bf16
      topk_float.nan_and_inf_largest_f16
      topk_float.nan_and_inf_largest_f32
      topk_float.nan_and_inf_select_bf16
      topk_float.nan_and_inf_select_f16
      topk_float.nan_and_inf_select_f32
      topk_float.nan_and_inf_smallest_bf16
      topk_float.nan_and_inf_smallest_f16
      topk_float.nan_and_inf_smallest_f32
      topk_float.quantized_router_bf16
      topk_float.quantized_router_f16
      topk_float.quantized_router_f32
      topk_float.router_bf16
      topk_float.router_f16
      topk_float.router_f32
      topk_float.select_vocab_bf16
      topk_float.select_vocab_f16
      topk_float.select_vocab_f32
      topk_float.smallest_bf16
      topk_float.smallest_f16
      topk_float.smallest_f32
      topk_float.top1_ties_bf16
      topk_float.top1_ties_f16
      topk_float.top1_ties_f32
      topk_float.top1_ties_width_64_bf16
      topk_float.top1_ties_width_64_f16
      topk_float.top1_ties_width_64_f32
      topk_float.top1_vocab_bf16
      topk_float.top1_vocab_f16
      topk_float.top1_vocab_f32
      topk_float.top1_vocab_ties_bf16
      topk_float.top1_vocab_ties_f16
      topk_float.top1_vocab_ties_f32
      # CPU engine: mutable buffers are not supported.
      gdn_float.quantized_layer_decode_f32
      gdn_float.quantized_layer_decode_restart_f32
      gdn_float.quantized_layer_decode_saved_state_f32
      gdn_float.quantized_layer_decode_wide_f32
      # CPU engine: functionalize_aliases rejects the select.int view.
      gdn_float.recurrent_qwen35_f32
      gdn_float.recurrent_small_f32
      # CPU engine has no provider for aten.silu.default.
      silu_float.activation_bf16
      silu_float.activation_f16
      silu_float.activation_f32
      moe_float.quantized_experts_top2_f32
      moe_float.quantized_experts_top8_f32
      # CPU engine: functionalize_aliases rejects the expand view.
      moe_float.quantized_experts_top1_f32
      # CPU engine: provider selection fails (error 16).
      moe_float.quantized_gemma4_block_f32
      # CPU engine: execution fails (error 33).
      moe_float.quantized_qwen35_block_f32
      # CPU engine: provider selection fails (error 16).
      gdn_float.native_rule_qwen35_1_f32
      gdn_float.native_rule_qwen35_64_f32
      gdn_float.native_rule_small_1_f32
      gdn_float.native_rule_small_8_f32
      gdn_float.native_rule_small_100_f32
      gdn_float.native_rule_snapshots_2_of_4_f32
      gdn_float.native_rule_snapshots_4_of_4_f32
      gdn_float.native_rule_snapshots_9_of_4_f32
      # CPU engine: mutable buffers are not supported.
      gdn_float.quantized_layer_native_decode_restart_f32
      gdn_float.quantized_layer_native_decode_wide_f32
      gdn_float.quantized_layer_native_prefill_8_f32
      # CPU engine: mutable buffers are not supported.
      index_put_float.last_rows_f32
      index_put_float.one_row_at_offset_f32
      index_put_float.rows_at_offset_f32
      # CPU engine: functionalize_aliases rejects the unsqueeze view.
      sdpa_float.causal_decode_d128_f32
      sdpa_float.causal_decode_d256_f32
      sdpa_float.causal_decode_d512_f32
      sdpa_float.causal_decode_d64_f32
      sdpa_float.causal_decode_gqa8_f32
      sdpa_float.causal_prefill_d128_f32
      sdpa_float.causal_prefill_d256_f32
      sdpa_float.causal_prefill_d512_f32
      sdpa_float.causal_prefill_d64_f32
      sdpa_float.causal_prefill_gqa1_f32
      sdpa_float.causal_prefill_gqa4_f32
      sdpa_float.causal_prefill_repeat_kv_f32
      sdpa_float.gemma_global_decode_256_keys_f32
      sdpa_float.gemma_global_decode_f32
      sdpa_float.gemma_global_prefill_f32
      sdpa_float.gemma_sliding_decode_f32
      sdpa_float.shared_masks_decode_f32
      sdpa_float.shared_masks_prefill_f32
      sdpa_float.sliding_decode_f32
      sdpa_float.sliding_prefill_f32
      sdpa_grouped_float.gqa6_d256_decode_f16
      sdpa_grouped_float.gqa6_d256_decode_f32
      sdpa_grouped_float.gqa6_d256_prefill_f16
      sdpa_grouped_float.gqa6_d256_prefill_f32
      # CPU engine: provider selection fails (error 16).
      rms_norm_float.hidden_5120_f32
      rms_norm_float.hidden_5120_weight_f32
  )
  list(JOIN _native_cpu_engine_gaps ":" _native_cpu_gaps)
  add_test(NAME native_cpu_sample_test_static_float
           COMMAND native_cpu_sample_test --packages=${_native_op_samples}
                   --gtest_filter=*_float.*:-*.dynamic_*:${_native_cpu_gaps}
  )
  target_compile_options(
    native_cpu_sample_test
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
endif()
