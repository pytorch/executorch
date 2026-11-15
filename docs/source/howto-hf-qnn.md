# HF → ExecuTorch → QNN: from stock transformers to tokens

## Scope and status

This guide uses public ExecuTorch source plus the HF-static draft stack and **unmodified stock transformers**. It does not use a private transformers branch, `sitecustomize`, or the optional `register_io_contract` hook. The device runner is `llama_main`, not Hugging Face's Python generator.

Clean-room inputs: transformers main `626e62ef889c9b77c4d1425e076b17ee098ae925` (`5.26.0.dev0`), torch `2.14.0+cpu`, Python 3.12, QAIRT/QNN **2.51.40**, Android NDK r27c. SDK 2.51.0 is publicly downloadable from the Qualcomm link below; 2.51.40 is the installed toolchain used for this validation. Do not substitute an SDK version silently: compile and deploy the same SDK libraries.

**Validated:** SmolLM2-135M-Instruct FP16, Qwen3-0.6B FP16 and Qwen3-0.6B quantized v2 run end to end on a real Galaxy S25 (`SM8750`, Android 16) with stock transformers and SDK 2.51.40. Current-main runs do not contain the SDK-2.48 workaround #25345. Independent float regressions compare every real logit row, valid per-layer K/V and raw counters with unexported stock HF. The repaired stack also exports and runs SmolLM2 on pinned #25795. These are local, unpushed ExecuTorch fixes; use the supplied git bundle rather than assuming the public fork tip is already fixed.

## 1. Source and environment (Linux x86-64)

On an internet-enabled machine:

```bash
mkdir -p "$HOME/hf-qnn" && cd "$HOME/hf-qnn"
export WORKDIR="$PWD"
git clone --recursive https://github.com/pytorch/executorch.git
cd executorch
git remote add fork https://github.com/psiddh/executorch.git
git fetch fork npu/pr13-docs
git switch -c hf-qnn fork/npu/pr13-docs
# The public fork tip is still unmodified; import the repaired SDK2.51 branch.
git fetch /path/to/e2e-cleanroom-final.bundle 'refs/heads/e2e/repaired-main-no25345:refs/heads/hf-qnn-fixed'
git switch hf-qnn-fixed
git submodule update --init --recursive
python3.12 -m venv "$WORKDIR/venv"
source "$WORKDIR/venv/bin/activate"
export PIP_USER=0 PIP_CONFIG_FILE=/dev/null
./install_executorch.sh
pip install 'transformers @ git+https://github.com/huggingface/transformers.git@626e62ef889c9b77c4d1425e076b17ee098ae925'
pip install -r backends/qualcomm/requirements.txt
export EXECUTORCH_ROOT="$PWD"
export PYTHONPATH="$WORKDIR${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch,transformers; from transformers.exporters import DynamoExporter; print(torch.__version__, transformers.__version__)'
```

The exporter requires stock `multi_token_decode=True` and `ExportedComponent.program`. Fixed-method specialization accepts the public `cache_*` input names. The optional HF Python I/O registration tests skip explicitly when their hook is unavailable; this does **not** disable the graph or ExecuTorch-runtime tests.

## 2. Toolchains

Download/install QAIRT through Qualcomm Software Center and Android NDK through the Android SDK manager. Public QNN 2.51.0 ZIP:

```bash
curl -L 'https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.51.0.260929/v2.51.0.260929.zip' -o qairt.zip
curl -L 'https://dl.google.com/android/repository/android-ndk-r27c-linux.zip' -o android-ndk.zip
unzip qairt.zip
unzip android-ndk.zip
export QNN_SDK_ROOT=/absolute/path/to/qairt-sdk
export ANDROID_NDK_ROOT=/absolute/path/to/android-ndk-r27c
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Check `sdk.yaml` and `source.properties`; QNN_SDK_ROOT must contain `include/QNN`, `lib`, and `QNN_README.txt`. These paths are toolchains, not another checkout's build products.

## 3. Build fresh host QNN bindings and Android llama_main

Separate build trees avoid mixing host and Android CMake caches. No root access is needed.

```bash
cd "$EXECUTORCH_ROOT"
cmake -S . -B build-x86 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/build-x86" -DQNN_SDK_ROOT="$QNN_SDK_ROOT" \
  -DEXECUTORCH_BUILD_QNN=ON -DEXECUTORCH_BUILD_DEVTOOLS=ON \
  -DEXECUTORCH_BUILD_EXTENSION_LLM=ON -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON \
  -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
  -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
  -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
  -DEXECUTORCH_BUILD_KERNELS_QUANTIZED_AOT=ON \
  -DEXECUTORCH_ENABLE_EVENT_TRACER=ON -DEXECUTORCH_ENABLE_LOGGING=ON \
  -DPYTHON_EXECUTABLE="$(command -v python)"
cmake --build build-x86 -j8 --target install
cp build-x86/backends/qualcomm/Py*.so backends/qualcomm/python/
cp build-x86/kernels/quantized/libquantized_ops_aot_lib.so kernels/quantized/
cp schema/program.fbs schema/scalar_type.fbs exir/_serialize/
export LD_LIBRARY_PATH="$PWD/build-x86/lib:$QNN_SDK_ROOT/lib/x86_64-linux-clang${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cmake -S . -B build-android -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/build-android" -DQNN_SDK_ROOT="$QNN_SDK_ROOT" \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-30 \
  -DEXECUTORCH_BUILD_QNN=ON -DEXECUTORCH_BUILD_DEVTOOLS=ON \
  -DEXECUTORCH_BUILD_EXTENSION_LLM=ON -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON \
  -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
  -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
  -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
  -DEXECUTORCH_ENABLE_EVENT_TRACER=ON -DEXECUTORCH_ENABLE_LOGGING=ON \
  -DPYTHON_EXECUTABLE="$(command -v python)"
cmake --build build-android -j8 --target install
cmake -S examples/models/llama -B build-android-llama \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-30 \
  -DCMAKE_PREFIX_PATH="$PWD/build-android;$PWD/build-android/third-party/gflags" \
  -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH -DEXECUTORCH_ENABLE_LOGGING=ON \
  -DPYTHON_EXECUTABLE="$(command -v python)"
cmake --build build-android-llama -j8
```

The final runner is `build-android-llama/llama_main`; the QNN runtime backend is `build-android/lib/executorch/backends/qualcomm/libqnn_executorch_backend.so`. It links the QNN I/O allocator and selects `HfStaticIOManager` from PTE metadata.

## 4. Fetch public model snapshots, then export offline

```bash
hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir "$WORKDIR/models/SmolLM2-135M-Instruct"
hf download Qwen/Qwen3-0.6B --local-dir "$WORKDIR/models/Qwen3-0.6B"
# Optional; requires your own approved HF access, never somebody else's token:
hf download meta-llama/Llama-3.2-1B --local-dir "$WORKDIR/models/Llama-3.2-1B"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
mkdir -p "$WORKDIR/artifacts" "$WORKDIR/logs"

python -m executorch.backends.qualcomm.utils.hf_static \
  --model "$WORKDIR/models/SmolLM2-135M-Instruct" --soc_model SM8750 \
  --max_seq_len 1024 --hybrid --prefill_len 32 \
  --output "$WORKDIR/artifacts/smollm2-fp16.pte"
python -m executorch.backends.qualcomm.utils.hf_static \
  --model "$WORKDIR/models/Qwen3-0.6B" --soc_model SM8750 \
  --max_seq_len 1024 --hybrid --prefill_len 32 \
  --output "$WORKDIR/artifacts/qwen3-fp16.pte"
python -m executorch.backends.qualcomm.utils.hf_static \
  --model "$WORKDIR/models/Qwen3-0.6B" --recipe_id Qwen/Qwen3-0.6B \
  --soc_model SM8750 --max_seq_len 1024 --hybrid --prefill_len 32 --quantize --calibration_new_tokens 32 \
  --output "$WORKDIR/artifacts/qwen3-quantized.pte"
# Optional Llama run:
python -m executorch.backends.qualcomm.utils.hf_static \
  --model "$WORKDIR/models/Llama-3.2-1B" --recipe_id meta-llama/Llama-3.2-1B \
  --soc_model SM8750 --max_seq_len 1024 --hybrid --prefill_len 32 --quantize --calibration_new_tokens 32 \
  --output "$WORKDIR/artifacts/llama32-quantized.pte"
```

**Local paths need an explicit recipe ID**; otherwise the exact-name recipe lookup selects its default rather than the model's tuned Qualcomm recipe. The exporter reads FP32 weights and lowers floating-point compute to HTP FP16. Quantized exports default to contract v2: transposed uint16 keys, uint16 values/logits and recorded encodings. Eight fixed calibration prompts are included; this guide caps generated calibration tokens at 32 per prompt (and SeqMSE's first prompt), retaining the recipe's `seq_mse_candidates=50` setting (50 coarse and 50 fine candidates). The default without `--calibration_new_tokens` still fills the context; a context-1024 Qwen3 CPU calibration ran for over 25 minutes before being stopped for this bounded validation profile. Even the bounded export took about one hour on this host because SeqMSE searches block-quantized weights; the limit does not make those searches cheap. Treat calibration settings as part of the results, not as interchangeable recipes. Run one large export at a time. Do not compare throughput across different context/chunk/calibration settings.

## 5. Get a real S25 and push/run

An outside user can use their USB-connected S25 directly with `adb`. Confirm `ro.soc.model` is `SM8750` and `ro.product.model` identifies the S25. For internal validation, discover the AWS Device Farm target first:

```bash
env -u https_proxy -u http_proxy -u HTTPS_PROXY -u HTTP_PROXY -u NO_PROXY \
  ek re lease -j '{"platform":"aws-df","android_device_name":"Samsung Galaxy S25","android_os_version":"16"}' \
  --json --wait-for-android-device --queue-timeout-in-secs 300 --runtime-limit-in-secs 3500 \
  --android-run-adb-root false --android-disable-selinux false \
  --report "$WORKDIR/logs/s25-lease.json"
env -u https_proxy -u http_proxy -u HTTPS_PROXY -u HTTP_PROXY -u NO_PROXY ek al -x -j
# Internal commands below are wrapped as:
# env -u https_proxy -u http_proxy -u HTTPS_PROXY -u HTTP_PROXY -u NO_PROXY ek ar '<leased local_serial>' adb ...
```

The AWS lease ends within one hour and cannot be extended; prepare PTEs before leasing when possible. The generic `ek re list-targets` inventory does not enumerate AWS phones; its empty AWS result is not a capacity check. The lease ID is required for release. Do not substitute an emulator for the hardware result. The rest of this section is ordinary public ADB; internal leased-device runs use `env -u https_proxy -u http_proxy -u HTTPS_PROXY -u HTTP_PROXY -u NO_PROXY ek ar '<local_serial>' adb --reason '<why this validation step is needed>'` before each ADB subcommand. Meta's ADB wrapper consumes `--reason`; it is not a flag for upstream ADB.

```bash
export DEVICE_DIR=/data/local/tmp/hf_qnn_cleanroom
adb shell getprop ro.product.model
adb shell getprop ro.soc.model
adb shell "mkdir -p '$DEVICE_DIR'"
adb push "$EXECUTORCH_ROOT/build-android-llama/llama_main" "$DEVICE_DIR/"
adb push "$EXECUTORCH_ROOT/build-android/lib/executorch/backends/qualcomm/libqnn_executorch_backend.so" "$DEVICE_DIR/"
adb push "$QNN_SDK_ROOT/lib/aarch64-android/libQnnHtp.so" "$DEVICE_DIR/"
adb push "$QNN_SDK_ROOT/lib/aarch64-android/libQnnSystem.so" "$DEVICE_DIR/"
adb push "$QNN_SDK_ROOT/lib/aarch64-android/libQnnHtpV79Stub.so" "$DEVICE_DIR/"
adb push "$QNN_SDK_ROOT/lib/hexagon-v79/unsigned/libQnnHtpV79Skel.so" "$DEVICE_DIR/"
adb push "$QNN_SDK_ROOT/lib/aarch64-android/libQnnHtpPrepare.so" "$DEVICE_DIR/"
adb shell "chmod 755 '$DEVICE_DIR/llama_main'"

# Repeat this pair for each PTE with its OWN model tokenizer.json.
adb push "$WORKDIR/artifacts/smollm2-fp16.pte" "$DEVICE_DIR/model.pte"
adb push "$WORKDIR/models/SmolLM2-135M-Instruct/tokenizer.json" "$DEVICE_DIR/tokenizer.json"
adb shell "cd '$DEVICE_DIR' && LD_LIBRARY_PATH='$DEVICE_DIR' ADSP_LIBRARY_PATH='$DEVICE_DIR' \
  ./llama_main --model_path=model.pte --tokenizer_path=tokenizer.json \
  --prompt='The capital of France is' --max_new_tokens=64 --temperature=0 --cpu_threads=1"
```

Expected successful boundary: `I/O contract: hf_static`, loaded `prefill`/`decode`, readable generated tokens, and the runner's prefill/decoding throughput stats. For quality, also use model-appropriate chat templates (Qwen3 can emit a thinking block). A nonzero exit, QNN error, replacement characters or repetitive nonsense is **not** a success. Preserve full stdout/stderr. Repeat each configuration three times with the same prompt/64-token budget, report separate median decode and prefill tok/s, and mark text coherence from the actual output. Record SDK, SoC, context 1024 and chunk 32 beside every result.

The previous private Qwen3 results (34.5/803 FP16; 102.5/1968 quantized decode/prefill tok/s) are reference numbers, not clean-room measurements.

## Reproduce the measured three-run profile

The measurements use the same 103-word question, model-specific stock chat templates (Qwen3 thinking disabled), context 1024, prefill 32, greedy sampling, a 64-new-token budget and one CPU thread. SmolLM2's template yields 144 prompt tokens; Qwen3's yields 127. Generate the prompt files without downloading anything:

```bash
python - <<'PY'
from pathlib import Path
from transformers import AutoTokenizer
import os
root = Path(os.environ["WORKDIR"])
question = (
    "Explain why the sky looks blue during the day and often appears red or orange near sunset. "
    "Give a clear answer for a curious student, using plain English and a few concrete examples. "
    "Describe how sunlight interacts with air molecules, why different colors scatter by different amounts, "
    "and what changes when the Sun is low on the horizon. Do not use equations, do not repeat the question, "
    "and do not include a list of unrelated facts. Focus on the main physical cause rather than describing atmospheric weather. "
    "End with one short sentence that a child could remember about the color of the sky."
)
assert len(question.split()) == 103
for model in ("SmolLM2-135M-Instruct", "Qwen3-0.6B"):
    tokenizer = AutoTokenizer.from_pretrained(root / "models" / model, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    (root / "artifacts" / f"{model}-prompt.txt").write_text(prompt)
PY

# Set the three matching files before each model's runs.
PTE="$WORKDIR/artifacts/qwen3-quantized.pte"
TOKENIZER="$WORKDIR/models/Qwen3-0.6B/tokenizer.json"
PROMPT="$WORKDIR/artifacts/Qwen3-0.6B-prompt.txt"
adb push "$PTE" "$DEVICE_DIR/model.pte"
adb push "$TOKENIZER" "$DEVICE_DIR/tokenizer.json"
adb push "$PROMPT" "$DEVICE_DIR/prompt.txt"
for run in 1 2 3; do
  adb shell "cd '$DEVICE_DIR' && LD_LIBRARY_PATH='$DEVICE_DIR' ADSP_LIBRARY_PATH='$DEVICE_DIR' \
    ./llama_main --model_path=model.pte --tokenizer_path=tokenizer.json \
    --prompt_file=prompt.txt --max_new_tokens=64 --temperature=0 --cpu_threads=1" \
    > "$WORKDIR/logs/qwen3-quantized-run${run}.log" 2>&1
done
```

Repeat with `smollm2-fp16.pte` and SmolLM2's tokenizer/prompt, then `qwen3-fp16.pte` and Qwen3's tokenizer/prompt. Internal runs prefix each `adb` subcommand with the Enkaku/`--reason` wrapper described above. Preserve the `PyTorchObserver` JSON lines and take separate medians of `decode_token_per_sec` and `prefill_token_per_sec`; each measured run generated 63 decode tokens after its first prefill token.

| Program | Precision | Median decode / prefill tok/s | Coherent output | SDK |
|---|---|---|---|---|
| SmolLM2-135M, repaired current main without #25345 | HTP FP16 compute / FP32 caches | 196.875 / 3348.84 | Yes | 2.51.40 |
| Qwen3-0.6B, repaired current main without #25345 | HTP FP16 compute / FP32 caches | 35.553 / 869.863 | Yes | 2.51.40 |
| Qwen3-0.6B, repaired current main without #25345 | Tuned 16a4w, v2 uint16 caches/logits | 100.159 / 2048.39 | Yes | 2.51.40 |
| SmolLM2-135M, repaired stack on pinned #25795 | HTP FP16 compute / FP32 caches | 198.113 / 3348.84 | Yes; same text | 2.51.40 |

The #25795 run used its own locally built runner/backend and a separately exported PTE. This proves SmolLM2 e2e there, not a full large-model quantized matrix on that PR. Current-main/no-#25345 runs prove the workaround is unnecessary for the three tested model/precision configurations. The first and second S25 leases were both cleaned and released.

Coherence means readable, non-garbled generated text, not factual accuracy or a perplexity result. The 64-token limit truncates longer answers. Previous private Qwen3 results (34.5/803 FP16; 102.5/1968 quantized; native 85.5/1419 decode/prefill) are references, not reruns: SDK, prompt and calibration settings differ. Llama-3.2-1B quantized was optional and not attempted within this validation window.

## 6. Tests and cleanup

```bash
cd "$EXECUTORCH_ROOT"
python -m pytest -q \
  extension/llm/export/test/test_hf_static.py \
  extension/llm/export/test/test_hf_static_stock.py \
  extension/llm/io_contracts/test/test_hf_static.py \
  backends/qualcomm/tests/test_hf_static.py \
  exir/tests/test_partitioner_transform_passes.py \
  backends/qualcomm/tests/test_partitioner_options.py \
  backends/qualcomm/tests/test_output_order.py \
  backends/qualcomm/tests/test_passes.py
cmake -S . -B build-runner-tests -DCMAKE_BUILD_TYPE=Release \
  -DEXECUTORCH_BUILD_TESTS=ON -DEXECUTORCH_BUILD_EXTENSION_LLM=ON \
  -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
  -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
  -DEXECUTORCH_BUILD_XNNPACK=OFF -DEXECUTORCH_BUILD_CPUINFO=OFF \
  -DEXECUTORCH_BUILD_PTHREADPOOL=OFF -DPYTHON_EXECUTABLE="$(command -v python)"
cmake --build build-runner-tests -j8 --target test_runner
ctest --test-dir build-runner-tests -R '^test_runner$' -V
cmake -S backends/qualcomm/tests -B build-qnn-tests \
  -DCMAKE_BUILD_TYPE=Release -DQNN_SDK_ROOT="$QNN_SDK_ROOT" \
  -DEXECUTORCH_BUILD_XNNPACK=OFF -DPYTHON_EXECUTABLE="$(command -v python)"
cmake --build build-qnn-tests -j8 --target qnn_io_buffer_allocator_test qnn_output_order_test
# Only on a branch retaining #25345:
# cmake --build build-qnn-tests -j8 --target qnn_shared_io_staging_test
ctest --test-dir build-qnn-tests -V

# Delete ONLY the directory created by this guide, not all /data/local/tmp.
adb shell "rm -rf '$DEVICE_DIR'"
# Internal lease, after cleanup:
ek re release '<lease session ID>'
```

Verified selected tests on repaired current main: 182 Python tests and 296 subtests passed, with only three optional HF-hook skips; 252 C++ runner tests passed with two existing skips. QNN C++ prerequisites passed 7/7 without #25345 and 11/11 with it. Pinned #25795 has 16 targeted host checks plus the separately exported, three-run S25 SmolLM2 e2e result above. The host HTP emulator rejects multi-method shared-weight contexts (`Shared weights buffer isn't supported on this platform`); do not substitute that host failure for an S25 result.
