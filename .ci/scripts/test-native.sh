#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euxo pipefail

component="${1:?Usage: test-native.sh <runtime|cpu|ggml-cpu|ggml-dl|ggml-cuda|ggml-rocm|ggml-metal|vulkan> [cmake options]}"
shift
build_dir="cmake-out/native-${component}"
# macOS has no nproc.
build_jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}"
cmake_args=()
targets=()
test_regex=""

case "${component}" in
  runtime)
    targets+=(native_runtime_test)
    test_regex='^native_runtime_test$'
    ;;
  cpu)
    # The CPU plan test covers ETDump tracing, including operator shapes.
    cmake_args+=(
      -DEXECUTORCH_BUILD_NATIVE_CPU=ON
      -DEXECUTORCH_BUILD_XNNPACK=ON
      -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON
      -DEXECUTORCH_BUILD_NATIVE_VISION_RUNNER=ON
      -DEXECUTORCH_BUILD_DEVTOOLS=ON
      -DEXECUTORCH_ENABLE_EVENT_TRACER=ON
      -DEXECUTORCH_CPU_XNNPACK_OPERATOR_SHAPES=ON
    )
    targets+=(native_cpu_engine_test cpu_plan_test run_classification_cpu native_cpu_sample_test)
    test_regex='^(native_cpu_engine|cpu_plan)_test$|^native_cpu_sample_test_static_float$'
    ;;
  ggml-cpu)
    cmake_args+=(
      -DEXECUTORCH_BUILD_NATIVE_GGML=ON
      -DEXECUTORCH_BUILD_NATIVE_TTS_RUNNER=ON
      -DEXECUTORCH_BUILD_XNNPACK=ON
      -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON
      -DEXECUTORCH_BUILD_KERNELS_LLM=ON
      -DEXECUTORCH_BUILD_NATIVE_LLM_RUNNER=ON
      -DEXECUTORCH_BUILD_NATIVE_VISION_RUNNER=ON
      -DGGML_NATIVE=OFF
      # native_batching_test links extension/llm/batching.
      -DEXECUTORCH_BUILD_EXTENSION_LLM=ON
      -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON
      -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON
      -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON
      -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON
    )
    targets+=(compare_ptn compare_pte)
    # TODO: run the other sample tests once they pass.
    targets+=(run_hf_llm_ggml et_audio audio_worker audio_server extension_audio_runtime_test test_audio_frontend log_mel_cli test_audio_worker_loop test_audio_server_cpp native_ggml_engine_test native_llm_runner_utils_test run_classification_ggml_cpu native_output_check_test native_ggml_sample_test native_batching_test run_dflash_ggml native_ggml_ptn_runner)
    test_regex='^native_(ggml_engine|llm_runner_utils|output_check)_test$|^extension_audio_runtime_test$|^test_audio_(frontend|worker_loop|server_cpp)$|^native_ggml_sample_test_(act_quant|no_linear)$'
    ;;
  ggml-dl)
    # Its check forces the x86-64 baseline CPU module, libggml-cpu-x64.so.
    if [[ "$(uname -m)" != "x86_64" ]]; then
      echo "ggml-dl needs an x86-64 host; this one is $(uname -m)" >&2
      exit 1
    fi
    cmake_args+=(
      -DEXECUTORCH_BUILD_NATIVE_GGML=ON
      -DEXECUTORCH_BUILD_NATIVE_LLM_RUNNER=ON
      -DGGML_NATIVE=OFF
      -DGGML_BACKEND_DL=ON
      -DGGML_CPU_ALL_VARIANTS=ON
      -DEXECUTORCH_BUILD_EXTENSION_LLM=ON
      -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON
      -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON
      -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON
      -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON
    )
    targets+=(run_hf_llm_ggml native_ggml_engine_test native_batching_test)
    test_regex='^native_ggml_engine_test$'
    ;;
  ggml-cuda)
    cmake_args+=(
      -DEXECUTORCH_BUILD_NATIVE_GGML=ON
      -DEXECUTORCH_BUILD_NATIVE_LLM_RUNNER=ON
      -DGGML_NATIVE=OFF
      -DGGML_CUDA=ON
      -DCMAKE_CUDA_ARCHITECTURES="${NATIVE_CUDA_ARCHITECTURES:-86}"
    )
    targets+=(run_hf_llm_ggml run_dflash_ggml native_ggml_engine_gpu_test)
    test_regex='^native_ggml_engine_gpu_test$'
    ;;
  ggml-rocm)
    rocm_llvm="${ROCM_PATH:-/opt/rocm}/lib/llvm/bin"
    # ROCm's clang compiles the host code too: the HIP objects call compiler
    # runtime helpers that an older host GCC's runtime lacks.
    cmake_args+=(
      -DEXECUTORCH_BUILD_NATIVE_GGML=ON
      -DEXECUTORCH_BUILD_NATIVE_LLM_RUNNER=ON
      -DGGML_NATIVE=OFF
      -DGGML_HIP=ON
      -DGPU_TARGETS="${NATIVE_HIP_ARCHITECTURES:-gfx950}"
      -DCMAKE_C_COMPILER="${rocm_llvm}/clang"
      -DCMAKE_CXX_COMPILER="${rocm_llvm}/clang++"
      -DCMAKE_HIP_COMPILER="${rocm_llvm}/clang++"
    )
    if [[ -n "${NATIVE_HIP_FLAGS:-}" ]]; then
      cmake_args+=(-DCMAKE_HIP_FLAGS="${NATIVE_HIP_FLAGS}")
    fi
    targets+=(run_hf_llm_ggml run_dflash_ggml native_ggml_engine_gpu_test)
    test_regex='^native_ggml_engine_gpu_test$'
    ;;
  ggml-metal)
    cmake_args+=(
      -DEXECUTORCH_BUILD_NATIVE_GGML=ON
      -DEXECUTORCH_BUILD_NATIVE_LLM_RUNNER=ON
      -DGGML_NATIVE=OFF
      -DGGML_METAL=ON
      -DGGML_METAL_EMBED_LIBRARY=ON
    )
    targets+=(run_hf_llm_ggml)
    ;;
  vulkan)
    cmake_args+=(
      -DEXECUTORCH_BUILD_NATIVE_VULKAN=ON
      -DEXECUTORCH_BUILD_NATIVE_TTS_RUNNER=ON
      -DEXECUTORCH_BUILD_NATIVE_VISION_RUNNER=ON
      -DEXECUTORCH_BUILD_NATIVE_LLM_RUNNER=ON
      -DEXECUTORCH_VULKAN_SHADER_COMPILE_NTHREADS="${build_jobs}"
    )
    targets+=(native_vulkan_engine run_classification run_hf_llm_vulkan et_audio_vulkan extension_audio_runtime_test native_vulkan_engine_test native_vulkan_passes_test native_runner_utils_test)
    test_regex='^native_((vulkan_passes|runner_utils)_test|vulkan_engine_test(_writeback)?)$|^extension_audio_runtime_test$'
    ;;
  *)
    echo "Unknown native component: ${component}" >&2
    exit 1
    ;;
esac

configure_args=(
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DPYTHON_EXECUTABLE="$(command -v python)"
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON
  -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF
  -DEXECUTORCH_BUILD_NATIVE=ON
  "${cmake_args[@]}" "$@"
)
cmake -S . -B "${build_dir}" -DEXECUTORCH_BUILD_TESTS=ON "${configure_args[@]}"
cmake --build "${build_dir}" \
  --parallel "${build_jobs}" \
  --target "${targets[@]}"
if [[ -n "${test_regex}" ]]; then
  ctest --test-dir "${build_dir}" --verbose \
    -R "${test_regex}" --output-on-failure --no-tests=error --timeout 120 \
    | tee "${build_dir}/ctest.log"
  # ctest passes a GoogleTest case that skips. These skip for a reason of the
  # host or the build, not of the code.
  host_skips=(
    # CI's file system keeps the pages the test needs evicted.
    GgmlEngineTest.CompilePrefaultsConstantsReadInPlace
  )
  if [[ "${component}" == "ggml-dl" ]]; then
    # It builds CPU modules only; GpuUnavailableOnCpuVariant runs instead.
    host_skips+=(GgmlEngineTest.UsesAGpuModuleOnCpuVariant)
  fi
  skipped="$(grep -oE '\[  SKIPPED \] [A-Za-z0-9_/]+\.[A-Za-z0-9_/]+' \
    "${build_dir}/ctest.log" | awk '{print $NF}' | sort -u || true)"
  unexpected="$(grep -vxF -f <(printf '%s\n' "${host_skips[@]}") \
    <<<"${skipped}" || true)"
  if [[ "${component}" != "vulkan" && -n "${unexpected}" ]]; then
    echo "ctest skipped GoogleTest cases: ${unexpected//$'\n'/ }" >&2
    exit 1
  fi
fi

if [[ "${component}" == "ggml-cuda" ]]; then
  # An application links the installed engine through find_package(executorch).
  # The install gets its own configure without tests: their fixtures need the
  # executorch Python package, which this job doesn't install.
  install_dir="${build_dir}-install"
  cmake -S . -B "${install_dir}/build" \
    -DCMAKE_INSTALL_PREFIX="${PWD}/${install_dir}/prefix" "${configure_args[@]}"
  cmake --build "${install_dir}/build" --parallel "${build_jobs}" --target install
  cmake -S backends/native/test/install -B "${install_dir}/test" -G Ninja "$@" \
    -DCMAKE_PREFIX_PATH="${PWD}/${install_dir}/prefix"
  cmake --build "${install_dir}/test"
  "${install_dir}/test/native_ggml_install_test"
fi

if [[ "${component}" == ggml* ]]; then
  export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
  export FLATC_EXECUTABLE="${FLATC_EXECUTABLE:-${PWD}/${build_dir}/third-party/flatc_ep/bin/flatc}"
  llm_runner="${build_dir}/backends/native/examples/hf_llm/runtime/run_hf_llm_ggml"
  device=gpu
  glimmer_flags=()
  if [[ "${component}" == "ggml-cpu" ]]; then
    device=cpu
    AUDIO_WORKER="${PWD}/${build_dir}/backends/native/examples/audio_server/audio_worker" \
      ET_AUDIO="${PWD}/${build_dir}/backends/native/examples/tts/et_audio" \
      AUDIO_SERVER_CPP="${PWD}/${build_dir}/backends/native/examples/audio_server/audio_server" \
      LOG_MEL_CLI="${PWD}/${build_dir}/backends/native/examples/audio_server_frontend/log_mel_cli" \
      COMPARE_PTN="${PWD}/${build_dir}/backends/native/examples/extension_audio_runtime/compare_ptn" \
      COMPARE_PTE="${PWD}/${build_dir}/backends/native/examples/extension_audio_runtime/compare_pte" \
      TOKENIZER_RESOURCES="${PWD}/extension/llm/tokenizers/test/resources" \
      python -m unittest \
        extension/audio/apps/server/conformance/test_asr_e2e.py \
        extension/audio/apps/server/conformance/test_tts_e2e.py \
        extension/audio/apps/server/frontend/tests/test_whisper_log_mel_parity.py \
        extension/audio/apps/server/python/tests/test_audio_server.py \
        extension/audio/runtime/models/phonon/test/test_phonon_session.py \
        extension/audio/runtime/models/pocket_tts/test/test_pocket_tts_session.py \
        extension/audio/runtime/models/qwen3_tts/test/test_qwen3_tts_session.py \
        extension/audio/runtime/models/supertonic/test/test_supertonic_session.py \
        extension/audio/runtime/models/whisper/test/test_whisper_session.py \
        extension/audio/runtime/tts/testing/test/test_compare_tts.py
    python .ci/scripts/test_native_llm_runner.py --runner "${llm_runner}"
    # native_batching_test skips without its packages, so export them and fail if
    # any case still skips.
    toy_package="${PWD}/${build_dir}/native_batching_toy.ptn"
    python backends/native/test/llm/batching/export_toy_llm.py "${toy_package}"
    multimodal_toy="${PWD}/${build_dir}/native_batching_toy_multimodal.ptn"
    python backends/native/test/llm/batching/export_toy_llm.py \
      "${multimodal_toy}" --multimodal
    bound_toys=()
    for tokens in 129 130 256; do
      bound_toys+=("${PWD}/${build_dir}/native_batching_toy_multimodal_${tokens}.ptn")
      python backends/native/test/llm/batching/export_toy_llm.py \
        "${bound_toys[-1]}" --multimodal --max_seq_length "${tokens}"
    done
    embedding_min_2_toy="${PWD}/${build_dir}/native_batching_toy_embedding_min_2.ptn"
    python backends/native/test/llm/batching/export_toy_llm.py \
      "${embedding_min_2_toy}" --multimodal --token_embedding_min_rows 2
    ET_NATIVE_BATCHING_PTN="${toy_package}" \
      ET_NATIVE_BATCHING_MULTIMODAL_PTN="${multimodal_toy}" \
      ET_NATIVE_BATCHING_MULTIMODAL_BOUND_PTNS="$(IFS=:; echo "${bound_toys[*]}")" \
      ET_NATIVE_BATCHING_EMBEDDING_MIN_2_PTN="${embedding_min_2_toy}" \
      "${build_dir}/backends/native/test/native_batching_test" \
      | tee "${build_dir}/native_batching_test.log"
    if grep -q "SKIPPED" "${build_dir}/native_batching_test.log"; then
      echo "native_batching_test skipped a case" >&2
      exit 1
    fi
    python -m pytest backends/native/test/test_hf_whisper.py
    # The image encoder tests skip without the Transformers Native pins, which
    # this job installs, a PTN runner or the exporter's command line, so fail if
    # any case skips.
    exporter="${PWD}/${build_dir}/export_image_encoder"
    cat >"${exporter}" <<'EOF'
#!/bin/sh
exec python -m executorch.backends.native.examples.hf_llm.export_image_encoder "$@"
EOF
    chmod +x "${exporter}"
    GGML_VISION_PTN_RUNNER="${PWD}/${build_dir}/backends/native/test/native_ggml_ptn_runner" \
      GGML_VISION_EXPORTER="${exporter}" python -m pytest -v -rs \
      extension/llm/export/image_encoder/test/test_image_encoder.py \
      backends/native/test/test_gguf_mmproj.py \
      backends/native/test/test_export_image_encoder.py |
      tee "${build_dir}/image_encoder.log"
    if grep -q "SKIPPED" "${build_dir}/image_encoder.log"; then
      echo "the image encoder tests skipped a case" >&2
      exit 1
    fi
    # The export tests build small Transformers models on the CPU, so fail if
    # any case skips.
    python -m pytest -v -rs backends/native/examples/hf_llm/test_export_hf_llm.py |
      tee "${build_dir}/export_hf_llm.log"
    if grep -q "SKIPPED" "${build_dir}/export_hf_llm.log"; then
      echo "test_export_hf_llm.py skipped a case" >&2
      exit 1
    fi
  fi
  if [[ "${component}" == "ggml-dl" ]]; then
    device=cpu
    # The tests are built beside the backend modules, which they load.
    module_dir="${PWD}/${build_dir}/backends/native/runtime/engine/ggml/ggml/backends"
    toy_package="${PWD}/${build_dir}/native_batching_toy.ptn"
    python backends/native/test/llm/batching/export_toy_llm.py "${toy_package}"
    multimodal_toy="${PWD}/${build_dir}/native_batching_toy_multimodal.ptn"
    python backends/native/test/llm/batching/export_toy_llm.py \
      "${multimodal_toy}" --multimodal
    bound_toys=()
    for tokens in 129 130 256; do
      bound_toys+=("${PWD}/${build_dir}/native_batching_toy_multimodal_${tokens}.ptn")
      python backends/native/test/llm/batching/export_toy_llm.py \
        "${bound_toys[-1]}" --multimodal --max_seq_length "${tokens}"
    done
    embedding_min_2_toy="${PWD}/${build_dir}/native_batching_toy_embedding_min_2.ptn"
    python backends/native/test/llm/batching/export_toy_llm.py \
      "${embedding_min_2_toy}" --multimodal --token_embedding_min_rows 2
    ET_NATIVE_BATCHING_PTN="${toy_package}" \
      ET_NATIVE_BATCHING_MULTIMODAL_PTN="${multimodal_toy}" \
      ET_NATIVE_BATCHING_MULTIMODAL_BOUND_PTNS="$(IFS=:; echo "${bound_toys[*]}")" \
      ET_NATIVE_BATCHING_EMBEDDING_MIN_2_PTN="${embedding_min_2_toy}" \
      "${module_dir}/native_batching_test" 2>&1 \
      | tee "${build_dir}/native_batching_test.log"
    if grep -q "SKIPPED" "${build_dir}/native_batching_test.log"; then
      echo "native_batching_test skipped a case" >&2
      exit 1
    fi
    grep "load_backend: loaded CPU backend from" "${build_dir}/native_batching_test.log"
    # A directory holding only the baseline CPU module forces that variant.
    x64_dir="${PWD}/${build_dir}/ggml_cpu_x64"
    if [[ ! -f "${module_dir}/libggml-cpu-x64.so" ]]; then
      echo "ggml-dl built no libggml-cpu-x64.so in ${module_dir}" >&2
      exit 1
    fi
    mkdir -p "${x64_dir}"
    ln -sf "${module_dir}/libggml-cpu-x64.so" "${x64_dir}/"
    glimmer_flags=(--runner_flag="--backend_dir=${x64_dir}")
  fi
  python .ci/scripts/test_native_muse_glimmer.py \
    --runner "${llm_runner}" --device "${device}" \
    ${glimmer_flags[@]+"${glimmer_flags[@]}"} | tee "${build_dir}/muse_glimmer.log"
  if [[ "${component}" == "ggml-dl" ]]; then
    grep -F "loaded CPU backend from ${x64_dir}/libggml-cpu-x64.so" \
      "${build_dir}/muse_glimmer.log"
  fi
  case "${component}" in
    ggml-cpu | ggml-cuda | ggml-rocm)
      dflash_runner="${PWD}/${build_dir}/backends/native/examples/hf_llm/runtime/run_dflash_ggml"
      dflash_env=(DFLASH_DEVICE="${device}")
      dflash_tests=(backends/native/examples/hf_llm/test_dflash_runner.py)
      if [[ "${device}" == "gpu" ]]; then
        dflash_env+=(GGML_GPU_ONLY_RUNNER="${dflash_runner}")
        dflash_runner="${PWD}/.ci/scripts/ggml_gpu_only.py"
      else
        dflash_tests+=(backends/native/examples/hf_llm/test_export_dflash.py)
      fi
      if [[ "${component}" == "ggml-rocm" ]]; then
        # Golden draft-sample checks select with exact_topk_for_testing, whose
        # whole-row ARGSORT HIP runs on the CPU; only those runs may place it
        # there.
        dflash_env+=(
          GGML_GPU_ONLY_SAMPLE_CPU_OPS=ARGSORT
          "GGML_GPU_ONLY_SAMPLE_CPU_OPS_NOTE=exact_topk_for_testing (golden draft samples) argsorts whole rows on the CPU on HIP"
        )
      fi
      allowed_log="${PWD}/${build_dir}/ggml_gpu_only_allowed.log"
      rm -f "${allowed_log}"
      dflash_rc=0
      env "${dflash_env[@]}" GGML_GPU_ONLY_ALLOWED_LOG="${allowed_log}" \
        RUN_DFLASH="${dflash_runner}" python -m pytest "${dflash_tests[@]}" ||
        dflash_rc=$?
      if [[ -s "${allowed_log}" ]]; then
        sort "${allowed_log}" | uniq -c
      fi
      if [[ "${dflash_rc}" -ne 0 ]]; then
        exit "${dflash_rc}"
      fi
      ;;
  esac
  case "${component}" in
    ggml-cpu | ggml-cuda | ggml-rocm)
      # The batching example's runner and worker on an installed engine,
      # built as `make muse-glimmer-batching-native` builds them.
      cmake --preset llm-release "${configure_args[@]}" -DGGML_OPENMP=OFF
      cmake --build cmake-out --parallel "${build_jobs}" --target install
      mg_args=()
      if [[ "${component}" == "ggml-rocm" ]]; then
        mg_args+=(
          -DCMAKE_C_COMPILER="${rocm_llvm}/clang"
          -DCMAKE_CXX_COMPILER="${rocm_llvm}/clang++"
          -DCMAKE_PREFIX_PATH="${PWD}/cmake-out;${ROCM_PATH:-/opt/rocm}"
        )
      fi
      mg_targets=(muse_glimmer_batching_runner muse_glimmer_batching_worker)
      if [[ "${component}" == "ggml-cpu" ]]; then
        # The encoder and bridge tests build vision packages with the schema
        # header generated in this build tree.
        mg_args+=(
          -DMUSE_GLIMMER_BUILD_BATCHING_TESTS=ON
          -DMUSE_GLIMMER_NATIVE_SCHEMA_INCLUDE_DIR="${PWD}/${build_dir}/backends/native/runtime/include"
        )
        mg_targets+=(
          muse_glimmer_native_vision_inputs_test
          muse_glimmer_native_vision_encoder_test
          muse_glimmer_native_vision_bridge_test
        )
      fi
      mg_dir="${PWD}/cmake-out/examples/models/muse-glimmer-batching"
      (
        cd examples/models/muse-glimmer
        cmake --preset muse-glimmer-native -G Ninja -B "${mg_dir}" \
          "${mg_args[@]}"
      )
      cmake --build "${mg_dir}" --parallel "${build_jobs}" \
        --target "${mg_targets[@]}"
      if [[ "${component}" == "ggml-cpu" ]]; then
        # The bridge test serves the multimodal toy exported above.
        for suite in inputs encoder bridge; do
          ET_NATIVE_BATCHING_MULTIMODAL_PTN="${multimodal_toy}" \
            "${mg_dir}/muse_glimmer_native_vision_${suite}_test" |
            tee "${build_dir}/native_vision_${suite}_test.log"
          if grep -q "SKIPPED" "${build_dir}/native_vision_${suite}_test.log"; then
            echo "muse_glimmer_native_vision_${suite}_test skipped a case" >&2
            exit 1
          fi
        done
      fi
      export ET_NATIVE_DFLASH_FIXTURES="${PWD}/${build_dir}/dflash_fixtures"
      python backends/native/test/llm/dflash/export_dflash_fixtures.py \
        "${ET_NATIVE_DFLASH_FIXTURES}"
      export ET_NATIVE_VISION_FIXTURE="${PWD}/${build_dir}/vision_fixture.ptn"
      python backends/native/test/export_muse_glimmer_vision_fixture.py \
        "${ET_NATIVE_VISION_FIXTURE}"
      worker="${mg_dir}/muse_glimmer_batching_worker"
      # The cases that need a worker built without logging skip.
      startup_skips=(
        NativeDFlashWorkerTest::test_draft_statistics_print_without_logging
        NativeDFlashWorkerTest::test_refusals_name_their_check_without_logging
      )
      if [[ "$(id -u)" -eq 0 ]]; then
        # Root reads through the unsearchable directory this case needs.
        startup_skips+=(
          NativeDFlashWorkerTest::test_refuses_a_missing_draft_by_name
        )
      fi
      if [[ "${device}" == "gpu" ]]; then
        # Every case runs the worker with --native_device=gpu, so it must see
        # the GPU first.
        "${worker}" --backend=native --native_list_devices | python -c '
import json, sys
devices = json.load(sys.stdin)["devices"]
if not any(d["gpu_index"] == 0 for d in devices):
    sys.exit(f"the batching worker reports no GPU 0: {json.dumps(devices)}")
'
        startup_skips+=(
          NativeDFlashWorkerTest::test_the_cpu_needs_an_explicit_opt_in
        )
      fi
      ET_NATIVE_BATCHING_DEVICE="${device}" \
        ET_NATIVE_BATCHING_RUNNER="${mg_dir}/muse_glimmer_batching_runner" \
        ET_NATIVE_BATCHING_WORKER="${worker}" \
        python -m pytest -v -rs \
        examples/models/muse-glimmer/runtime/test_native_startup.py |
        tee "${build_dir}/native_startup.log"
      skipped="$(grep -oE '::[A-Za-z0-9_]+::[A-Za-z0-9_]+ SKIPPED' \
        "${build_dir}/native_startup.log" | sed -E 's/^:://; s/ SKIPPED$//' |
        sort -u || true)"
      unexpected="$(grep -vxF -f <(printf '%s\n' "${startup_skips[@]}") \
        <<<"${skipped}" || true)"
      if [[ -n "${unexpected}" ]]; then
        echo "test_native_startup.py skipped: ${unexpected//$'\n'/ }" >&2
        exit 1
      fi
      ;;
  esac
fi
