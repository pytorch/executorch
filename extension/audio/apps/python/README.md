# Python audio runtime

Build `_audio` with the [audio server options](../server/README.md#build),
`-DEXECUTORCH_BUILD_AUDIO_PYBIND=ON` and `-DCMAKE_POSITION_INDEPENDENT_CODE=ON`.
Use static ExecuTorch and GGML libraries. The bindings use pybind11 and NumPy.

```sh
cmake --build cmake-out --target _audio
cmake --install cmake-out --component audio_python --prefix /path/to/site-packages
```

```python
from executorch.extension.audio.apps.python import AsrModel, TtsModel, write_wav

voice = TtsModel("./phonon")
write_wav("hello.wav", voice.synthesize("Hello there."), voice.sample_rate)
recognizer = AsrModel("./whisper")
text = recognizer.transcribe("speech.wav").text
```

Some models clean up text, such as its punctuation and capitals. Pass
`normalize_text=False` to skip that, or your own function that takes the text and
its language. A model may call it on the whole text, its pieces, or both, so
cleaning text twice must give the same result as cleaning it once.
`voice.normalize_text(text)` runs the model's own rules, so your function can add
to them.

`voice.stream(text, on_chunk)` calls back with mono float32 PCM. Return `False`
to stop. `transcribe` takes a WAV path, or mono float PCM in `[-1, 1]` with its
sample rate. The audio must match the model's rate. `transcribe_features` takes
log-mels shaped `[mel_bins, frames]`. `AudioPackage(path)` inspects a directory
before opening its model. Each package runs one inference at a time.

In Linux CMake builds, the first `.pte` model sets the thread count for all of
them (4 by default). Later ones must match it or omit `threads`. In other
builds, omit `threads` for `.pte`.
