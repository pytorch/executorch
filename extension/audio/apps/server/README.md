# ExecuTorch Audio Server

OpenAI-compatible TTS HTTP server backed by a C++ JSONL `audio_worker`. It
serves any text-input model in the
[TTS model registry](../../runtime/tts/TtsModels.cpp), from a `.ptn` package on
ggml or a `.pte` program on ExecuTorch.

## Architecture

The diagram shows a `.ptn` package. For `.pte`, `PteModelDir` loads the program,
and the session runs it on ExecuTorch instead of `ptn::Session`.

![ExecuTorch Audio Server Architecture](docs/architecture.png)

Source: [`docs/architecture.mmd`](docs/architecture.mmd) (`mmdc -i docs/architecture.mmd -o docs/architecture.png -b white -w 1600 -s 2`).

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
cmake --build cmake-out --target audio_worker

# Buck
buck2 build //executorch/extension/audio/apps/server/cpp:audio_worker
```

## Run

Export a [model](../../export/README.md), then start the server. The command
below exports a `.ptn`; add `--backend xnnpack` for a `.pte`. If the directory
has both formats, the worker runs the `.pte`. CMake builds without XNNPACK
support only `.ptn`.

```sh
python -m executorch.extension.audio.export \
  --model gradium/phonon-31m-en --out-dir exports/phonon
pip install -r extension/audio/apps/server/python/requirements.txt
python -m executorch.extension.audio.apps.server.python.server \
  --worker-bin cmake-out/backends/native/examples/audio_server/audio_worker \
  --model-dir exports/phonon --model-id phonon

# Buffered WAV (default)
curl -s http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model":"phonon","input":"Hello.","voice":"default"}' -o hello.wav

# Streaming raw s16le PCM
curl -s http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model":"phonon","input":"Hello.","voice":"default","response_format":"pcm"}' -o hello.pcm
```

## Endpoints and Fields

- `GET /health`, `GET /v1/models`, `POST /v1/audio/speech`
- Fields: `model`, `input`, `voice` (`default`, or OpenAI aliases with `--allow-openai-voice-aliases`), `response_format` (`wav` | `pcm`), `stream_format` (`audio`), `speed` (`1.0`), `temperature`, `seed`

WAV responses report `complete` or `truncated` in the `X-ExecuTorch-TTS-Status` header. Streamed PCM sends its headers first, so the server only logs a warning when a model limit cuts it short.
