# HF → ExecuTorch → QNN: from stock transformers to tokens

This guide exports a Hugging Face model with the stock transformers Exporters API, lowers it to a QNN `.pte` in the NPU cache contract, and runs it with `llama_main` on a Snapdragon phone over `adb`.

Tested with transformers main `626e62ef889c` (`5.26.0.dev0`), the torch version `install_executorch.sh` installs, QAIRT/QNN 2.51 and Android NDK r27c, on a Galaxy S25 (SM8750). Python 3.12 is required. Compile and deploy with the same QNN SDK version.

## 1. Source and environment (Linux x86-64)

The code is in this PR stack; its top branch is `npu/pr13-docs` on the fork.

```bash
mkdir -p "$HOME/hf-qnn" && cd "$HOME/hf-qnn"
export WORKDIR="$PWD"
git clone https://github.com/pytorch/executorch.git
cd executorch
git fetch https://github.com/psiddh/executorch.git npu/pr13-docs
git switch -c hf-qnn FETCH_HEAD
git submodule update --init --recursive
python3.12 -m venv "$WORKDIR/venv"
source "$WORKDIR/venv/bin/activate"
./install_executorch.sh
pip install 'transformers @ git+https://github.com/huggingface/transformers.git@626e62ef889c9b77c4d1425e076b17ee098ae925'
pip install -r backends/qualcomm/requirements.txt
export EXECUTORCH_ROOT="$PWD"
python -c 'import torch, transformers; from transformers.exporters import DynamoExporter; print(torch.__version__, transformers.__version__)'
```

## 2. Toolchains

Install QAIRT from Qualcomm Software Center and the Android NDK:

```bash
curl -L 'https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.51.0.260929/v2.51.0.260929.zip' -o qairt.zip
curl -L 'https://dl.google.com/android/repository/android-ndk-r27c-linux.zip' -o android-ndk.zip
unzip qairt.zip
unzip android-ndk.zip
export QNN_SDK_ROOT=/absolute/path/to/qairt-sdk
export ANDROID_NDK_ROOT=/absolute/path/to/android-ndk-r27c
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

`QNN_SDK_ROOT` must contain `include/QNN` and `lib`.

## 3. Build the host QNN bindings and Android `llama_main`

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
export LD_LIBRARY_PATH="$PWD/build-x86/lib:$LD_LIBRARY_PATH"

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

This produces `build-android-llama/llama_main` and `build-android/lib/executorch/backends/qualcomm/libqnn_executorch_backend.so`. The runner reads the I/O contract from the `.pte` and picks the matching cache manager.

## 4. Export

```bash
hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir "$WORKDIR/models/SmolLM2-135M-Instruct"
hf download Qwen/Qwen3-0.6B --local-dir "$WORKDIR/models/Qwen3-0.6B"
mkdir -p "$WORKDIR/artifacts"

# FP16
python -m executorch.backends.qualcomm.utils.hf_static \
  --model "$WORKDIR/models/SmolLM2-135M-Instruct" --soc_model SM8750 \
  --max_seq_len 1024 --hybrid --prefill_len 32 \
  --output "$WORKDIR/artifacts/smollm2-fp16.pte"

# Quantized with Qualcomm's tuned recipe for the model
python -m executorch.backends.qualcomm.utils.hf_static \
  --model "$WORKDIR/models/Qwen3-0.6B" --recipe Qwen3_0_6B_HFQuantRecipe \
  --soc_model SM8750 --max_seq_len 1024 --hybrid --prefill_len 32 \
  --quantize --calibration_new_tokens 32 \
  --output "$WORKDIR/artifacts/qwen3-quantized.pte"
```

Quantized exports use the NPU cache contract (v2): transposed uint16 keys, uint16 values and logits, with the encodings recorded in the `.pte`. `--calibration_new_tokens` bounds calibration; without it calibration fills the context and takes much longer. A quantized export takes about an hour on a typical host because of SeqMSE.

### Python API

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from executorch.backends.qualcomm.utils.hf_static import export_hf_static

model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
program = export_hf_static(model, tokenizer, "SM8750", max_seq_len=1024, prefill_len=32)
with open("smollm2-fp16.pte", "wb") as f:
    program.write_to_file(f)
```

## 5. Run on the phone

```bash
export DEVICE_DIR=/data/local/tmp/hf_qnn
adb shell getprop ro.soc.model   # SM8750 for S25
adb shell "mkdir -p $DEVICE_DIR"
adb push "$EXECUTORCH_ROOT/build-android-llama/llama_main" "$DEVICE_DIR/"
adb push "$EXECUTORCH_ROOT/build-android/lib/executorch/backends/qualcomm/libqnn_executorch_backend.so" "$DEVICE_DIR/"
for lib in libQnnHtp.so libQnnSystem.so libQnnHtpV79Stub.so libQnnHtpPrepare.so; do
  adb push "$QNN_SDK_ROOT/lib/aarch64-android/$lib" "$DEVICE_DIR/"
done
adb push "$QNN_SDK_ROOT/lib/hexagon-v79/unsigned/libQnnHtpV79Skel.so" "$DEVICE_DIR/"
adb shell "chmod 755 $DEVICE_DIR/llama_main"

# Each .pte runs with its own model's tokenizer.
adb push "$WORKDIR/artifacts/smollm2-fp16.pte" "$DEVICE_DIR/model.pte"
adb push "$WORKDIR/models/SmolLM2-135M-Instruct/tokenizer.json" "$DEVICE_DIR/tokenizer.json"
adb shell "cd $DEVICE_DIR && LD_LIBRARY_PATH=$DEVICE_DIR ADSP_LIBRARY_PATH=$DEVICE_DIR \
  ./llama_main --model_path=model.pte --tokenizer_path=tokenizer.json \
  --prompt='The capital of France is' --max_new_tokens=64 --temperature=0 --cpu_threads=1"
```

Quantized Qwen3 with its chat template (greedy decoding of a quantized model on a bare prompt can repeat itself):

```bash
python - <<'PY'
import os
from transformers import AutoTokenizer
workdir = os.environ["WORKDIR"]
tokenizer = AutoTokenizer.from_pretrained(f"{workdir}/models/Qwen3-0.6B")
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is the capital of France? Answer in two sentences."}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
open(f"{workdir}/artifacts/qwen3-prompt.txt", "w").write(prompt)
PY
adb push "$WORKDIR/artifacts/qwen3-quantized.pte" "$DEVICE_DIR/model.pte"
adb push "$WORKDIR/models/Qwen3-0.6B/tokenizer.json" "$DEVICE_DIR/tokenizer.json"
adb push "$WORKDIR/artifacts/qwen3-prompt.txt" "$DEVICE_DIR/prompt.txt"
adb shell "cd $DEVICE_DIR && LD_LIBRARY_PATH=$DEVICE_DIR ADSP_LIBRARY_PATH=$DEVICE_DIR \
  ./llama_main --model_path=model.pte --tokenizer_path=tokenizer.json \
  --prompt_file=prompt.txt --max_new_tokens=64 --temperature=0 --cpu_threads=1"
```

For other SoCs, use that SoC's `--soc_model` at export and its HTP stub/skel libraries (for example V75 for SM8650, V73 for SM8550).

A successful run logs `I/O contract: hf_static`, loads `prefill` and `decode`, prints readable text and ends with the runner's prefill and decode tok/s.

## Results (Galaxy S25, SDK 2.51, context 1024, prefill chunk 32)

Median of three runs, 64 new tokens, greedy, one CPU thread, a 103-word prompt with each model's chat template:

| Model | Precision | Decode / prefill tok/s |
|---|---|---|
| SmolLM2-135M | FP16 | 196.9 / 3349 |
| Qwen3-0.6B | FP16 | 35.6 / 870 |
| Qwen3-0.6B | 16a4w (Qualcomm recipe), NPU contract v2 | 100.2 / 2048 |

## 6. Tests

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
ctest --test-dir build-qnn-tests -V
```
