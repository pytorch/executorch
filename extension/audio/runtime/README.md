# ExecuTorch audio runtime

The [TTS interface](tts/TtsModel.h) streams mono PCM to a callback.
Return `false` to stop synthesis. Copy any samples you need after the callback
returns.

## Model directories

Place the model's assets beside its program. The [Native loader](AudioModelDir.h)
reads the model name from the single `.ptn` package in the directory.
The [ExecuTorch loader](PteModelDir.h) requires a nonempty `model` string
constant in the single `.pte` program. You can rename the program without
changing which model the runner selects. The loader reads external weights
from all `.ptd` files in the directory. If the exporter set the
`methods_share_state` constant, methods share the memory of their mutable
buffers.

## Shared components

Models inspect metadata and signatures through [`ProgramRef`](common/Program.h).
Components run methods on contiguous buffers through `RunnerRef`. For `.ptn`,
these refer to a `ptn::Model` and a `ptn::Session`, respectively. For `.pte`,
both refer to a `PteProgram`, which implements `Program` using ExecuTorch's
`Module`.

The [Phonon session](models/phonon/PhononModel.cpp) uses FlowLM to generate
latents and Mimi to decode them into audio.

![Phonon model, session and components for .ptn and .pte](docs/architecture.png)

Run this command from the runtime directory to regenerate the image.
[Mermaid source](docs/architecture.mmd)

```bash
npx @mermaid-js/mermaid-cli@10 -i docs/architecture.mmd -o docs/architecture.png \
  -b white -w 1600 -s 2
```

## Public API

Depend on `tts:tts_models` for speech synthesis and add `:pte_model_dir` for
`.pte` programs. Pass the loaded directory and its `ProgramRef` to
`create_tts_model`. The [TTS registry](tts/TtsModels.cpp) selects the factory
by model name.

Query the model's capabilities, then call `create_session` with a `RunnerRef`
for the same program. Each `TtsSession` borrows its runner exclusively.
Keep the model and runner alive for the session's lifetime.

- For `.ptn`, create a separate `ptn::Session` for each stream. Keep the
  engine host alive until all its sessions have been destroyed.
- For `.pte`, use the same `PteProgram` for validation and execution.
  A loaded `.pte` program serves one session at a time.

Some models clean up the text before they split it, such as its punctuation and
capitals. To replace a model's rules, pass a
[`TextNormalizer`](tts/TextNormalizer.h) to `create_session` and keep it alive as
long as the session. To skip cleanup, set `TtsInput::normalize_text` to `false`.
This also skips it for the pieces of a long sentence, which then get no capital or
final period.

See the [TTS interface](tts/TtsModel.h) and [example caller](../apps/cli/et_audio.cpp).

### Building the CLI with CMake

Enable `EXECUTORCH_BUILD_NATIVE`, `EXECUTORCH_BUILD_NATIVE_TTS_RUNNER` and
an engine. `EXECUTORCH_BUILD_NATIVE_GGML` builds `et_audio`, and
`EXECUTORCH_BUILD_NATIVE_VULKAN` builds `et_audio_vulkan` for `.ptn`
packages on the Vulkan engine. Only `et_audio` takes `.pte`, which also needs
XNNPACK, the Module and Tensor extensions, and the optimized and LLM kernels.
The `ggml-cpu` and `vulkan` jobs in `.ci/scripts/test-native.sh` show the full
configurations.

`EXECUTORCH_BUILD_TESTS` adds `extension_audio_runtime_test`. GGML and
XNNPACK each add their [PCM comparison](CONTRIBUTING.md#tts-session-tests)
tool, `compare_ptn` and `compare_pte`.

## TTS profiling

The CLI reports timings to stderr unless you pass `--profile=false`.
`ttfa_ms` measures time to the first nonempty audio chunk. `rtf` divides
synthesis time, including callbacks, by the duration of the audio delivered.

In C++, pass a [`TtsProfile`](tts/TtsProfile.h) to
[`TtsSession::synthesize_profiled`](tts/TtsModel.h).

## Compatibility

The C++ API supports source compatibility. Rebuild callers when updating
the runtime. Each model checks the methods, metadata and assets it needs
when loading a directory.

See the [contributor guide](CONTRIBUTING.md) to implement and test a model.
