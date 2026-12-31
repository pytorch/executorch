# Adding a model to the audio runtime

Start with a model directory containing the program and its assets. If the
model also needs export support, see the [export contributor guide](../export/CONTRIBUTING.md).

## Model implementation

Place the model in `models/<name>/` and implement the interface for its audio
task. When an upstream reference runtime exists, follow its inference behavior.

Use the [validation helpers](common/ModelIo.h) to check method signatures,
metadata ranges and assets at load time. Errors should name the key, method
or file and explain what was expected and what was found.

Reuse components from `models/components/` and helpers from `common/`. Move
model-specific code into a shared directory when a second model needs it.

### ASR models

Implement [`AsrModel` and `AsrSession`](asr/AsrModel.h). Report the model's
capabilities and call `check_input` at the start of `transcribe`. Keep the
decoding loop and decoder state in the session.

Register `create_model` in the [ASR model table](asr/AsrModels.cpp) and add
the model's build target to [`asr_models`](asr/BUCK).

Compare `et_audio asr` with eager inference using the same features, decoder
prefix and token limit. Check both the token IDs and the decoded text, as in
the [Whisper session test](models/whisper/test/test_whisper_session.py).

### TTS models

Implement [`TtsModel` and `TtsSession`](tts/TtsModel.h). Report the model's
capabilities and call `check_input` at the start of `synthesize`. Keep the
synthesis loop in the session.

Put text cleanup in a [`TextNormalizer`](tts/TextNormalizer.h) and return it
from `text_normalizer()`. Each session must use the normalizer passed to
`create_session` instead, and none when `normalize_text` is `false`. Splitting
text into pieces needs the tokenizer and the model's limits, so keep it in the
model.

Use one factory for both `.ptn` and `.pte`, as in
[Phonon](models/phonon/PhononModel.cpp). Load assets from `AudioModelFiles`
and validate the program through `ProgramRef`. In `create_session`, pass the
caller's `RunnerRef` to each component that runs a method.

Register `create_model` in the [TTS model table](tts/TtsModels.cpp) and add
the model's build target to [`tts_models`](tts/BUCK).

#### Preset voices

Models with preset voices use [`Voices`](tts/Voices.h), supplying one function
that reads and checks a voice file from a path. It loads the default voice at
startup, fills `TtsCapabilities`, resolves `input.voice`, and caches one
additional voice per session in `Voices::Cache` so a damaged extra voice fails
only that request and leaves the previous voice working. Call `select` when
each request passes the voice data to the model, and `apply` when the voice is
written into the model's cache.

### Optional stage timings

Use [`TtsProfile::Scope`](tts/TtsProfile.h) with `input.profile` and a stage
name. Include backend synchronization and output readback. End the scope
before calling the audio callback. Repeated calls with the same name share
one timing record.

## TTS session tests

Test synthesis through `et_audio tts`. Test host logic such as text preparation
and chunking independently of the model.

For each supported format and backend, [compare PCM](tts/testing/BUCK)
against eager PyTorch or the upstream runtime. Match the checkpoint,
voice, language, speed, input and seed. Use zero temperature when supported.

For Native, run with defaults, then with the applicable [precision and
exact flags](../../../backends/native/runtime/engine/ggml/GgmlEngineFlags.cpp).
Keep the device and reference fixed.

## Pull requests

Use the title `[Audio][Runtime][Model] Add support for <model name>`.

List the devices used in the test plan. For each TTS run, report the
format, backend, nondefault flags, frame count (sample count if
frames are unavailable) and either SNR in dB or maximum absolute sample
error.

Include the following statement in the pull request.

"I or my agent have read `extension/audio/runtime/CONTRIBUTING.md`
and have followed it"

Submit required changes outside `extension/audio/runtime` in separate,
atomic pull requests.
