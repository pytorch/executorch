# ExecuTorch audio runtime

Use `et_audio tts` for speech synthesis and `et_audio asr` for automatic
speech recognition. `et_audio info --model_dir=DIR` lists a model's voices,
languages and controls.

```bash
et_audio tts --model_dir=phonon --text="Hello there." --output=hello.wav
```

For Python, see the [audio bindings](../apps/python/README.md).

## Model directories

Place the model's assets beside its program. The [Native loader](AudioModelDir.h)
reads the model name from the single `.ptn` package in the directory.
The [ExecuTorch loader](PteModelDir.h) requires a nonempty `model` string
constant in the single `.pte` program. You can rename the program without
changing which model the runner selects. The loader reads external weights
from all `.ptd` files in the directory. If the exporter set the
`methods_share_state` constant, methods share the memory of their mutable
buffers.

## Run Whisper on precomputed log-mel features

[Export](../export/README.md) a Native `.ptn` and transcribe one window.
For a `.pte`, replace `native` with `portable` or `xnnpack`.

`input_features.bin` contains raw float32 values in row-major
`[num_mel_bins, 2 * max_source_positions]` order, which is `[80, 3000]` for
`openai/whisper-tiny`:

```python
import soundfile
from transformers import WhisperFeatureExtractor

# 16 kHz mono, at most 30 s
audio, rate = soundfile.read("speech.wav", dtype="float32")
extractor = WhisperFeatureExtractor.from_pretrained("openai/whisper-tiny")
features = extractor(audio, sampling_rate=rate, return_tensors="np")
features.input_features.tofile("input_features.bin")
```

`mel_config.json` in the export directory records the log-mel recipe.

[Build `et_audio`](#building-the-cli-with-cmake), export the model and run it:

```bash
python -m executorch.extension.audio.export \
  --model openai/whisper-tiny --backend native --out-dir exports/whisper
cmake-out/backends/native/examples/tts/et_audio asr \
  --model_dir=exports/whisper --mel=input_features.bin
```

Whisper reads the decoder prefix, suppressed tokens and end-of-sequence (EOS)
tokens from the exported `generation_config.json`. A null language token at
position 1 triggers language detection. Pass `--language=fr` to choose the
language and keep the exported task, or `--prompt=prompt_ids.txt` to replace
the whole prefix using one token ID per line.

The runner decodes generated tokens with `tokenizer.json`. If it reaches
`--max_new_tokens` or fills the decoder context before EOS, it writes the
partial transcript and reports truncation on stderr.

To compare against eager inference, use the same features, prefix and token
limit. Supply `--expected=expected_ids.txt` with one token ID per line,
including the prefix and any generated EOS token. On a mismatch, the runner
prints both lists and exits with code 3.

## Shared components

Models inspect metadata and signatures through [`ProgramRef`](common/Program.h).
Components run methods on contiguous buffers through `RunnerRef`. For `.ptn`,
these refer to a `ptn::Model` and a `ptn::Session`, respectively. For `.pte`,
both refer to a `PteProgram`, which implements `Program` using ExecuTorch's
`Module`.

The [Phonon session](models/phonon/PhononModel.cpp) uses FlowLM to generate
latents and Mimi to decode them into audio.

### Model and session creation

![The CLI and Python bindings open audio packages and use the matching task model and runner.](docs/architecture.png)

### Whisper transcription

For each window, [Whisper](models/whisper/WhisperModel.cpp) runs `encoder`
once and passes its hidden states to `cross_kv`. This call returns no tensors.
It fills the shared key and value buffers that `decoder` reads at every step.

![Whisper uses the decoder logits to select tokens greedily until EOS or a limit, then returns the transcript, token IDs and status.](docs/whisper-asr.png)

Regenerate both diagrams from [architecture.mmd](docs/architecture.mmd) and
[whisper-asr.mmd](docs/whisper-asr.mmd) in this directory.

```bash
for diagram in architecture whisper-asr; do
  npx @mermaid-js/mermaid-cli@10.9.1 -i "docs/$diagram.mmd" -o "docs/$diagram.png" \
    -b white -w 1600 -s 2
done
```

## Public API

Open a model directory with [`AudioPackage`](AudioPackage.h), which takes either
format. Its `task()` tells you whether to call `create_tts_model` or
`create_asr_model` with its `files()` and `program()`. Pass the `RunnerRef` from
`start()` to the model's `create_session`. The [CLI](../apps/cli/et_audio.cpp)
handles both tasks this way. Each session borrows its runner exclusively. Keep
the package and model alive for the session's lifetime.

Depend on `:audio_package`, or on `:audio_package_ptn` to leave out `.pte`
support.

- For `.ptn`, pass `start()` a function that creates the engine host. Each call
  replaces the package's runner. To run several streams, load an
  [`AudioModelDir`](AudioModelDir.h) and create a `ptn::Session` for each one.
  Keep the engine host alive until all its sessions have been destroyed.
- For `.pte`, a loaded program serves one session at a time.

For [speech synthesis](tts/TtsModel.h), depend on
[`tts:tts_models`](tts/TtsModels.cpp). Query the model's capabilities before
preparing input. The callback receives mono PCM. Copy any samples you need
to keep before returning from the callback. Return `false` to stop synthesis.

Some models clean up text, such as its punctuation and capitals. To replace a
model's rules, pass a [`TextNormalizer`](tts/TextNormalizer.h) to `create_session`
and keep it alive as long as the session. To skip cleanup, set
`TtsInput::normalize_text` to `false`. This also skips it for the pieces of a long
sentence, which then get no capital or final period.

For [transcription](asr/AsrModel.h), depend on
[`asr:asr_models`](asr/AsrModels.cpp). Query the model's capabilities before
preparing input.

### Building the CLI with CMake

Enable `EXECUTORCH_BUILD_NATIVE`, `EXECUTORCH_BUILD_NATIVE_TTS_RUNNER` and
an engine. `EXECUTORCH_BUILD_NATIVE_GGML` builds `et_audio`, and
`EXECUTORCH_BUILD_NATIVE_VULKAN` builds `et_audio_vulkan` for `.ptn`
packages on the Vulkan engine. Only `et_audio` takes `.pte`, which also needs
XNNPACK, the Module and Tensor extensions, and the optimized and LLM kernels.
The `ggml-cpu` job in `.ci/scripts/test-native.sh` shows the full
configuration and runs the TTS and ASR session tests; the `vulkan` job shows
the Vulkan build.

`EXECUTORCH_BUILD_TESTS` adds `extension_audio_runtime_test`. GGML and
XNNPACK each add their [PCM comparison](CONTRIBUTING.md#tts-session-tests)
tool, `compare_ptn` and `compare_pte`.

## Profiling

The CLI reports load time and latency to stderr unless you pass
`--profile=false`. For speech synthesis, `ttfa_ms` measures time to the first nonempty audio chunk. `rtf` divides
synthesis time, including callbacks, by the duration of the audio delivered.

In C++, pass a [`TtsProfile`](tts/TtsProfile.h) to
[`TtsSession::synthesize_profiled`](tts/TtsModel.h).

## Compatibility

The C++ API supports source compatibility. Rebuild callers when updating
the runtime. Each model checks the methods, metadata and assets it needs
when loading a directory.

See the [contributor guide](CONTRIBUTING.md) to implement and test a model.
