# Exynos Backend examples

This directory contains examples for some AI models.

Please make sure you have built the library before you start,
if you have no idea how to build, please refer to [backend README](../../backends/samsung/README.md).

## Environment
We set up `PYTHONPATH` because it's easier to develop and import executorch Python APIs.
Users might also build and install executorch package as usual python package.
```bash
export PYTHONPATH=${EXECUTORCH_ROOT}/..
```

Note: Since we set `PYTHONPATH`, we may have issue with finding `program.fbs` and `scalar_type.fbs`
when we export a model. A workaround is that we copy them to directory `${EXECUTORCH_ROOT}/exir/_serialize/`.
We can find the files in `${EXECUTORCH_ROOT}/schema` or in
`${EXECUTORCH_ROOT}/pip-out/lib.linux-x86_64-cpython-310/executorch/exir/_serialize`.

## Device
Prepare an android phone with samsung exynos chip. Use `adb` to connect with the mobile phone.

Check the chip's version, when lower the model, set the corresponding chip version.

## Lowering

Before running an example, please copy python artifacts to target directory `PYTHON_TARGET_DIR`.
If you use `build.sh` script to compile samsung backend, please skip the copy step.

Set up `PYTHON_TARGET_DIR` to `${EXECUTORCH_ROOT}/backends/samsung/python`.
```bash
cp -rf ${EXECUTORCH_ROOT}/build_x86_64/backends/samsung/Py*.so ${PYTHON_TARGET_DIR}
cp -rf ${EXYNOS_AI_LITECORE_PATH}/python/snc_py_api*.so ${PYTHON_TARGET_DIR}
```

Take `EXECUTORCH_ROOT` as work directory and here is an example for ic3.
```bash
python -m executorch.examples.samsung.aot_compiler --chipset E9955 (or E9965) -m ic3 --output_dir ic3_artifact
```

Examples use "PerformanceMode.HIGH_PERFORMANCE" mode, this mode is experimental.
If you want to use this mode on your model, verify your model on devicefarm which can use samsung developer society site
firstly for checking stability. (https://soc-developer.semiconductor.samsung.com/)

### LLMs

`scripts/llm/llm.py` exports Llama 3.2 and Gemma 3, and `scripts/llm/export_gemma4.py`
exports Gemma 4 E2B to a single PTE. Without `--checkpoint_path`, the Gemma 4 script
downloads `google/gemma-4-E2B-it-qat-mobile-transformers` (a gated model: accept its
license and run `hf auth login` first).
```bash
python -m executorch.examples.samsung.scripts.llm.export_gemma4 -c E9965 \
    --quantize A16W4 --vision_quantize A16W8 --audio_quantize A16W8 \
    --output_path gemma4_e2b/gemma4_e2b_a16w4.pte
```

Both scripts also write `pos_embedding.bin` next to the PTE: the RoPE tables, float32
and headerless, one row per position from 0 to the max sequence length, written back to back.
Llama holds `cos, sin` of `[max_seq_len, head_dim]`; Gemma 3 holds global `cos, sin`
then local `cos, sin`, all `head_dim` wide; Gemma 4 holds the same four tables, the global
ones `global_head_dim` wide and the local ones `head_dim` wide. The Exynos LLM runner reads
it with `--pos_embedding_path` and slices the rows of the current positions.

The Gemma 4 PTE has these methods; the caller keeps the KV caches and builds the masks:

- `speech_transform(waveform[N]) -> log_mel[frames, 128]` (runs on XNNPACK).
- `audio_encoder(features[1, frames, 128], mask[1, frames]) -> (embeddings, valid_mask)`.
- `vision_encoder(pixel_values[1, patches, 768], pixel_position_ids[1, patches, 2])
  -> (embeddings, valid_mask)`; patches are 16x16x3 in [0, 1], position -1 marks padding.
- `text_decoder_prefill_forward` (`--prefill_len` tokens) and
  `text_decoder_decode_forward` (one token) take `input_ids`, `inputs_embeds`, `mm_mask`,
  the additive full-attention and sliding-window masks `[1, 1, T, max_seq_len]`, the
  global and local RoPE `cos, sin` rows of the T positions, and one K and one V cache of
  `max_seq_len - T` past positions per self-decoder layer (the first
  `num_hidden_layers - num_kv_shared_layers` layers).
  They return the logits followed by the K and V of the T new positions for each of
  those layers, which the caller writes into its caches. Image and audio positions carry
  `pad_token_id` in `input_ids`, their encoder embeddings in `inputs_embeds` and 1 in
  `mm_mask`.

## Building Executable
### Prerequisites
Please set up the backend before building the executable, See the [backend README](../../backends/samsung/README.md) for details.
### Building 'enn_executor_runner' for Android
```bash
export EXYNOS_AI_LITECORE_ROOT=/path/to/enn_sdk
export ANDROID_NDK_ROOT=/path/to/android_ndk
${EXECUTORCH_ROOT}/examples/samsung/build.sh
```
After the build completes, `enn_executor_runner` can be found at `${EXECUTORCH_ROOT}/build_samsung_android/examples/samsung/`
## Execution


After lowering, we could get a pte model and then run it on mobile phone.

#### Step 1: Push required ENN libraries and executor runner to device
```bash
DEVICE_DIR=/data/local/tmp/executorch
adb shell mkdir ${DEVICE_DIR}
adb push ${EXECUTORCH_ROOT}/build_samsung_android/examples/samsung/enn_executor_runner ${DEVICE_DIR}
```

#### Step 2: Indicate dynamic linkers and execute model
```bash
adb push ./ic3_exynos_fp32.pte ${DEVICE_DIR}
adb shell "cd ${DEVICE_DIR} \
           && export LD_LIBRARY_PATH=${DEVICE_DIR} \
           && ./enn_executor_runner -model ./ic3_exynos_fp32.pte -input ./ic3_input_0.bin --output_path ."
```

`enn_executor_runner` has more usages, please refer to the help message.
