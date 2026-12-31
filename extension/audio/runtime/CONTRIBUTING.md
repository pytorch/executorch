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

### TTS models

Implement [`TtsModel` and `TtsSession`](tts/TtsModel.h). Report the model's
capabilities and call `check_input` at the start of `synthesize`. Keep the
synthesis loop in the session.

Use one factory for both `.ptn` and `.pte`, as in
[Phonon](models/phonon/PhononModel.cpp). Load assets from `AudioModelFiles`
and validate the program through `ProgramRef`. In `create_session`, pass the
caller's `RunnerRef` to each component that runs a method.

Register `create_model` in the [TTS model table](tts/TtsModels.cpp) and add
the model's build target to [`tts_models`](tts/BUCK).

### Optional stage timings

Use [`TtsProfile::Scope`](tts/TtsProfile.h) with `input.profile` and a stage
name. Include backend synchronization and output readback. End the scope
before calling the audio callback. Repeated calls with the same name share
one timing record.

## TTS session tests

Unit-test host logic such as text preparation and chunking independently of
the model.

Run a real checkpoint on the same input in the session and in a reference
implementation (eager PyTorch or the upstream runtime). Use the same seed
and zero temperature when supported. Compare frame counts first, then use
signal-to-noise ratio or maximum absolute sample error to account for
floating-point differences between engines.

## Pull requests

Use the title `[Audio][Runtime][Model] Add support for <model name>`.

List the devices used in the test plan. For Native (`.ptn`) models, report
results against the same reference twice, first with the engine defaults,
then with the applicable `exact_*` and precision options enabled. Name the
options you changed in [`GgmlEngineOptions`](../../../backends/native/runtime/engine/ggml/GgmlEngine.h).
Keep the checkpoint, input, device and sampling settings fixed. For each
TTS run, report the frame count and either SNR in dB or maximum absolute
sample error.

Include the following statement in the pull request.

"I or my agent have read `extension/audio/runtime/CONTRIBUTING.md`
and have followed it"

Submit required changes outside `extension/audio/runtime` in separate,
atomic pull requests.
