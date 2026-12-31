# ExecuTorch Audio Server

OpenAI-compatible TTS and ASR HTTP server backed by a C++ JSONL `audio_worker`.
It serves any text-input model in the
[TTS model registry](../../runtime/tts/TtsModels.cpp) and any model in the
[ASR model registry](../../runtime/asr/AsrModels.cpp), from a `.ptn` package on
ggml or a `.pte` program on ExecuTorch. The C++ and Python servers have the same
TTS API, and only the C++ server transcribes. iOS apps can't start a child
process, so they embed `AudioServer` and run the worker on a thread with
`start_in_process_audio_worker`.

## Architecture

![ExecuTorch Audio Server Architecture](docs/architecture.png)

Source: [`docs/architecture.mmd`](docs/architecture.mmd) (`npx @mermaid-js/mermaid-cli@11.4.0 -i docs/architecture.mmd -o docs/architecture.png -b white -w 1600 -s 2`).

### In-process worker (iOS)

Pass `start_in_process_audio_worker` a function that calls
[`run_audio_worker`](cpp/audio_worker.h) with the streams and control descriptor
it receives.

`AudioWorkerClient::close()` cancels a running request and waits for the worker
to free its model. A worker thread can't be killed. If it ignores cancellation
past `cancel_grace_s`, the client detaches it and stays unhealthy: `/health`
returns `503` and new requests return `500` until the app restarts. The thread
keeps its model memory until the active call returns. An ASR decode can't be
cancelled, so closing the client or stopping the server during a long one has the
same effect. A crash in the worker takes the app down.

## Build

```sh
# CMake (.ptn and .pte)
cmake -S . -B cmake-out -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DEXECUTORCH_BUILD_NATIVE=ON -DEXECUTORCH_BUILD_NATIVE_GGML=ON \
  -DEXECUTORCH_BUILD_NATIVE_TTS_RUNNER=ON \
  -DEXECUTORCH_BUILD_XNNPACK=ON -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON \
  -DEXECUTORCH_BUILD_KERNELS_LLM=ON -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
  -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON
cmake --build cmake-out --target audio_worker audio_server

# Buck
buck2 build //executorch/extension/audio/apps/server/cpp:audio_worker \
  //executorch/extension/audio/apps/server/cpp_server:audio_server
```

## Run

Export a [model](../../export/README.md), then start either server. The command
below exports a `.ptn`; add `--backend xnnpack` for a `.pte`. If the directory
has both formats, the worker runs the `.pte`. CMake builds without XNNPACK
support only `.ptn`. An ASR package also needs `mel_config.json`, which the
export writes.

`audio_server` starts the `audio_worker` in its own directory. Buck builds the two
in separate directories, so there also pass `--worker-bin`.

```sh
python -m executorch.extension.audio.export \
  --model MODEL_ID --out-dir /path/to/model-dir

# C++ control plane (no Python runtime required)
cmake-out/backends/native/examples/audio_server/audio_server \
  --model-dir /path/to/model-dir

# Python control plane (TTS only)
pip install -r extension/audio/apps/server/python/requirements.txt
python -m executorch.extension.audio.apps.server.python.server \
  --worker-bin cmake-out/backends/native/examples/audio_server/audio_worker \
  --model-dir /path/to/model-dir

# TTS: buffered WAV (default)
curl -s http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model":"executorch","input":"Hello.","voice":"default"}' -o hello.wav

# TTS: streaming raw s16le PCM
curl -s http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model":"executorch","input":"Hello.","voice":"default","response_format":"pcm"}' -o hello.pcm

# ASR: transcribe a WAV file at the model's sample rate
curl -s http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=executorch -F file=@speech.wav
```

## Endpoints and Fields

- `GET /health`: `200` with `{"status": "ok"}`, or `503` once the worker exits or
  fails.
- `GET /v1/models`: `task`, `sample_rate` and `languages`. TTS models add `voices`,
  `supports_temperature`, `supports_speed` and `normalizes_text`. ASR models add
  the log-mel shape, `hop_length` and `detects_language`.

### `POST /v1/audio/speech`

- `model`, `input`, `response_format` (`wav` or `pcm`), `stream_format` (`audio`), `temperature`, `seed`
- `voice`: a name from `/v1/models`, or `default` for the model's default voice (`--allow-openai-voice-aliases` maps OpenAI voice names to `default`)
- `language`: a BCP 47 tag from `/v1/models`; omit for the model's default
- `speed`: `0.25` to `4.0`, or only `1.0` when `supports_speed` is false
- `normalize_text`: `false` skips the model's own cleanup of punctuation and capitals, also for the pieces of a long sentence. It has no effect when `normalizes_text` is false.

WAV responses report `complete` or `truncated` in the `X-ExecuTorch-TTS-Status` header. Streamed PCM sends its headers first, so the server only logs a warning when a model limit cuts it short.

### `POST /v1/audio/transcriptions`

The body is `multipart/form-data`.

- `model`, `response_format` (`json` or `text`)
- `file`: a mono or stereo WAV at `sample_rate`, up to `max_frames * hop_length` samples (30 s for Whisper)
- `language`: a tag from `/v1/models`; omit to detect it if the model can

The largest body depends on `max_frames` and never exceeds 16 MiB; a larger one gets `413`, and one that takes more than 30 s to arrive gets `408`. While four requests with bodies are in flight, more get `503`. `X-ExecuTorch-ASR-Status` reports `truncated` when the model's token limit cut the transcript short, and otherwise `complete`.

If a client disconnects, the worker finishes the decode and stays usable. Stopping the server waits up to `--cancel-grace-s` for the decode, then stops the worker.
