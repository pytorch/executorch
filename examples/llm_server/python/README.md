# ExecuTorch LLM Server — Python

A thin OpenAI-compatible HTTP server for ExecuTorch LLMs. The Python process is
the **control plane** only — HTTP, OpenAI protocol, chat templating, tool
parsing, request validation. Model execution runs in a separate **C++ worker
process** that the server drives over a small JSONL protocol.
The control plane never loads a model, links a backend, or imports a runtime
pybind.

## Install

```bash
pip install -r requirements.txt
# transformers is optional but recommended for model-correct chat templates
pip install transformers
```

The server itself is pure Python (fastapi, pydantic, httpx). The model runs in a
C++ worker binary, usually built from a model example. `../cpp` contains the
shared worker-loop headers and tests used by those workers.

### Model & runtime requirements

LLM `.pte` files exported via `export_llm` use ExecuTorch custom/quantized ops:
`use_sdpa_with_kv_cache` → `llama::custom_sdpa`, and quantized exports
(`embedding_quantize`, `8da4w`, ...) → `quantized_decomposed` ops. The worker
binary links the kernel libraries that provide them (the C++ equivalents of
`-DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON` /
`-DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON`); see the canonical
[Llama README](../../../examples/models/llama/README.md). Without them the
worker fails to load the method.

Tokenizer: pass the model's tokenizer — `tokenizer.json` (HF, e.g. Qwen3) or
`tokenizer.model` (Llama); the worker auto-detects. If you see an RE2 lookahead
warning it falls back to PCRE2 and still works (build with
`-DSUPPORT_REGEX_LOOKAHEAD=ON` for the native regex path).

## Run the batching server

The dedicated launcher requires the new multiplexed worker; it never falls back
silently to a serialized legacy worker. For a compatible text-only MLX off-graph
export and a built `llm_worker`:

```bash
python -m executorch.examples.llm_server.python.serve \
    --worker-bin /path/to/llm_worker \
    --model-path /path/to/model.pte \
    --tokenizer-path /path/to/model-assets \
    --model-id llama1b \
    --max-context 1024 \
    --max-sessions 32 \
    --max-decode-sequences 16 \
    --assistant-header $'<|start_header_id|>assistant<|end_header_id|>\n\n'
```

Use the model's HF tokenizer **directory**, including its tokenizer configuration,
so native EOS detection matches the chat template. A supplied tokenizer JSON file
with sibling configuration is normalized to that directory. Other native tokenizer
files require an explicit `--hf-tokenizer` source. The HF template defaults to the
native tokenizer directory; `--hf-tokenizer` overrides it. Approximate ChatML
fallback is not enabled by this launcher.

`--max-context` is required and sets both the HTTP limit and native session-token
limit; choose a value supported by the export. Capacity defaults are
`--max-sessions 16`, `--max-decode-sequences 8`, `--max-inflight-requests 64`, and
`--prefix-cache-entries 0`. With prefix caching enabled, `--prefix-capture-slots 0`
(the default) automatically allows one pending prompt capture per admitted request,
bounded by `min(max_sessions, max_inflight_requests)`. A positive value overrides
this allowance; with `every`, lower values can leave replacements and retries
without a row, so they prefill cold. `--prefix-checkpoint-prompt-end initial` (the
default) captures the prompt end of each request that creates a session, including
every anonymous request. `every` captures the prompt end of every request and
requires `--prefix-cache-entries > 0`; each captured turn takes a cache entry.
Without periodic checkpoints, a prompt end already in the cache is refreshed instead
of cloned again, and a snapshot becomes reusable and frees its capture slot at the
source request's first output after the clone completes, or when the request
finishes. Capture is best effort. See the [batching guide](../spec/batching.md) for
what `every` reuses in practice and its MLX memory cost. Retained snapshots are
shared by all clients, and `cached_tokens` reports matches, so enable prefix caching
only when clients trust each other.
With periodic checkpoints enabled, automatic sizing uses at most two rows:
checkpoint collection is serialized, but one replacement can overlap. Explicit
values above two add unused row capacity in that mode.
`--prefix-checkpoint-prompt-end every` cannot be combined with a nonzero
`--prefix-checkpoint-interval`; the launcher and native worker reject that combination.
Logical sessions, packed decode width, and in-flight request capacity are independent
limits. Python concurrency follows advertised request capacity, not the single
native delivery thread. Python reads native async streams directly through bounded
per-request mailboxes, without a thread
pool or a second token queue. A paused consumer does not stall peers, but consumers
must not block the event loop; native callbacks must also do short, bounded,
nonblocking work. Prefix snapshots require extra native capacity, which the worker
provisions; ordinary continuation needs no prefix cache.
The HTTP defaults are `--host 127.0.0.1 --port 8000`.

Native worker startup runs inside the ASGI lifespan and awaits readiness before
accepting requests. Startup, generation, and awaited shutdown share the server's
event loop. Post-spawn startup failures also await worker cleanup. CLI validation
and chat-template preflight still happen before any worker is started.

The batching guide covers the native build, supported export contract, and
integration checks. The existing generic launcher below and Muse-specific
launcher are unchanged.

## Run a legacy worker

```bash
python -m executorch.examples.llm_server.python.server \
    --worker-bin /path/to/model_worker \
    --model-path /path/to/model.pte \
    --tokenizer-path /path/to/tokenizer.bin \
    --hf-tokenizer Qwen/Qwen2.5-Coder-7B-Instruct \
    --model-id qwen2.5-coder \
    --host 127.0.0.1 --port 8000
```

The server spawns the worker (it blocks until the worker has loaded the model and
reported ready, so a slow load surfaces at startup, not on the first request).

`--hf-tokenizer` is **required** (it applies the model's real `chat_template`)
unless you pass `--allow-chatml-fallback` to opt into approximate generic ChatML
— which is wrong for many instruct/tool models and can't reproduce controls like
`enable_thinking`.

Key flags:

| Flag | Effect |
|------|--------|
| `--hf-tokenizer` | model's HF chat template (required unless fallback) |
| `--assistant-header` | exact assistant generation header, including trailing whitespace (default: ChatML) |
| `--allow-chatml-fallback` | opt into approximate ChatML when no HF tokenizer |
| `--no-think` | default `enable_thinking=False` (e.g. Qwen3) |
| `--max-context N` | reject over-long prompts with 400 instead of failing mid-gen |
| `--num-runners N` | Worker processes — **1 only** (one worker hosts many isolated sessions on one weight load; more would duplicate weights) |
| `--worker-bin PATH` | path to a model worker binary that speaks the llm_server JSONL protocol |

Set `--assistant-header` to the model template's exact generation boundary when
it differs from ChatML. For Llama 3 templates, add
`--assistant-header $'<|start_header_id|>assistant<|end_header_id|>\n\n'` in Bash;
the `$'...'` quoting supplies literal newlines. The launcher warns once at startup
if the configured header is absent from a rendered probe. Unverified boundaries
use the rendered text, which can reduce KV reuse.

## Smoke test

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"<model-id>","messages":[{"role":"user","content":"hello"}]}'
```

## Terminal HUD

The batching launchers show a live ASCII dashboard in interactive terminals. Redirected output and
`TERM=dumb` keep plain logs. State colors distinguish active, completed, failed,
and cancelled requests; `NO_COLOR=1` keeps the HUD monochrome.

Requests are grouped by session ID, with active requests and the latest three
completed requests per session. Active sessions appear first; requests without a
session ID appear under "Ungrouped requests". The display fits the terminal and
updates in place. Native multiplexed-worker diagnostics appear in the recent
log lines instead of scrolling the terminal; redirect stderr for full logs.
All captured native stderr, including crash messages without a severity prefix,
is replayed after the HUD exits, along with Python warnings, errors, and tracebacks.
A process-exit fallback restores the terminal if the serving lifespan is skipped.
A rendering or diagnostics-storage failure restores the terminal and falls back
to plain logs. HUD initialization failures also fall back without stopping serving.
Prompt and response text are never displayed.

Session totals include all observed turns, including ones no longer displayed:
request/error/cancellation counts, generated tokens, average TTFT, prefill/decode
throughput, and cache reuse. Throughput uses total tokens divided by total phase
time; cache reuse uses total reused tokens divided by total prompt tokens.
Context is the latest reported prompt plus output length, not a cumulative sum.
Reset sets context to zero while retaining history and totals. Close removes
completed history; unfinished requests remain visible until they settle, and
queued requests are tracked under the reopened session. Failed close/reset
operations keep the group with unknown context (`--`) until another request
reports its state. Invalid session IDs do not create groups. Up to 32 inactive
groups are retained, plus all active groups.
Tracked session counts describe these observations, not native cache allocations.

The server header shows the listen address and aggregate prefill/decode tokens
per second since the model became ready, excluding model load and including idle
time. These use reported tokens divided by wall-clock uptime. Prefill
counts only newly processed prompt tokens. Worker counts arrive at turn end, so
these are averages since readiness, not live rates; incomplete requests contribute
once their terminal stats arrive. Per-request rates/counts stay `--` until reported.
TTFT timestamps the first nonempty worker text on receipt in Python, measured
from entry into the validated HTTP handler. It includes session waiting and
prompt preparation, but excludes HTTP transmission and response formatting. Text fragments are not used as token counts.

Embedders default to plain logs. The batching launchers enable `build_app(...,
hud=True, model_path=..., max_context=..., max_concurrent_requests=...)` and use
`capture_worker_logs()` to pass an explicit `stderr` to the worker. Legacy
launchers keep plain logs. The implementation lives in `hud/`. Noninteractive
output installs no collector or refresh task and leaves logging unchanged.

Runtime observers implement `GenerationObserver`: `output(arrived)` receives the
first nonempty text's monotonic arrival time, and `record_stats(stats)` receives
terminal worker statistics once. Both callbacks run on the runtime's event loop,
including when consumption is suspended or cancellation cleanup is pending. No
statistics callback occurs without a worker report; errors remain on the generation
iterator. The HTTP adapter separately accepts a HUD `Turn` for request accounting.

## Sessions

When the worker reports named-session capacity (a worker whose engine supports
it, usually launched with `--max-sessions N >= 2`), a request can target a
persistent per-conversation session:

- body `session_id`, or headers `X-ExecuTorch-Session-ID` / `session_id` /
  `x-session-affinity` (body wins) — a stable id reuses that session's KV across
  turns (warm resume).
- `POST /v1/sessions/{id}/reset` — clear its context, keep the slot.
- `DELETE /v1/sessions/{id}` — free its context and slot.

## Use from an agent harness

- **opencode** (`opencode.json`):
  ```json
  { "provider": { "executorch": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8000/v1" },
      "models": { "qwen2.5-coder": { "name": "Qwen2.5-Coder (ExecuTorch)" } } } } }
  ```
- **pi** (`~/.pi/agent/models.json`):
  ```json
  { "providers": { "executorch": {
      "baseUrl": "http://127.0.0.1:8000/v1", "api": "openai-completions",
      "apiKey": "x", "models": [ { "id": "qwen2.5-coder",
        "compat": { "sendSessionAffinityHeaders": true } } ] } } }
  ```
  `compat.sendSessionAffinityHeaders` makes pi route each conversation to its own
  session (per-conversation isolation + warm resume); without it every request
  uses an independent temporary session on the batching worker, or the anonymous
  scratch session on a legacy worker.

## Validate

Two layers, both contract-focused (assert on the wire, not internals):

```bash
# 1. Model-free tests — unit coverage plus loopback disconnect integration.
pip install pytest httpx tokenizers
pytest tests/

# 2. Conformance — black-box, against a LIVE server (real model, or llama.cpp/mlx-lm).
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 pytest ../conformance/test_openai_contract.py
```

Most of `tests/` builds a `SessionRuntime` over a single `FakeRunner`, so the
real server/protocol/streaming code is tested over HTTP without a `.pte`. The
worker JSONL protocol is covered separately by `tests/test_worker_client.py`,
and `tests/test_stream_disconnect.py` uses real loopback Uvicorn/TCP plus a
model-free subprocess to verify disconnect cancellation end to end.
The BPE splice tests use an in-memory tokenizer with no model downloads. Optional
integration tests use local tokenizer directories set with `QWEN_HF_DIR`,
`GEMMA_HF_DIR`, or `MUSE_GLIMMER_HF_DIR` and require `transformers`.

## Startup template configuration

`--chat-template-file PATH` selects a trusted UTF-8 Jinja file while retaining the
model adapter's tool-name formatting and parsing. The template must produce the
model's expected prompt and generation header. Omit the flag to keep the
launcher's usual template.

`--system-profile PATH` loads an optional JSON object at startup, for example:

```json
{"model_identity": "You are a museum guide.", "tool_use_instruction": "Use the catalog to look up an exhibit."}
```

For templates that support it, an operator can set `tool_schema_role` to
`"developer"` instead of the default `"system"`. An optional `developer_identity` is valid only with developer
placement. These are rendering hints for templates that support them; the
request's tool list and validation are unchanged.

`tool_preamble` supplies literal text before the tool definitions, distinct from
`tool_use_instruction` after them. `tool_recipient_order` may be `"declaration"`
(the default) or `"sorted"` (case-sensitive). This orders the tool names in the
recipient guide, not the schemas, tool calls, or tool results. The bundled Muse
Glimmer template supports both fields in either role.

A template can read these strings from `server_system_profile`; it controls
whether and where they appear. Neither the profile nor the template is chosen
from `chat_template_kwargs` on a request. This configures prompt text, not tool
permissions or model behavior guarantees. Keep templates and profiles in trusted
operator-controlled files.

## Independently tokenized user turns

A trusted Python adapter can mark a user turn that was tokenized as its own
sequence, rather than jointly with the surrounding conversation:

```python
from executorch.examples.llm_server.python.protocol import (
    ChatMessage,
    StandaloneUserMessage,
)

messages = [
    ChatMessage(role="user", content="Check the exhibit catalog."),
    ChatMessage(role="assistant", content="Which exhibit?"),
    StandaloneUserMessage(content="The observatory."),
]
```

The bundled Muse Glimmer template emits the tokenizer's beginning-of-sequence
(BOS) token before the marked turn's user header. Other templates must support
`starts_new_sequence` to honor it. The OpenAI HTTP schema is unchanged: a user
role alone does not imply standalone tokenization. Use the existing operator
profile or external template for task instructions.

## Architecture

Control plane (this dir, Python): an OpenAI adapter (`serving_chat`) over a
stateful `SessionRuntime`, using an async `MultiplexedWorkerClient` for native
batching or a synchronous `WorkerClient` for legacy workers. Native streams are
consumed directly; only the legacy path uses a thread pool and streaming bridge.
The control plane handles HTTP, chat templating, and tool parsing, with no CUDA,
model, or runtime pybind. Data plane (C++): a worker process that owns all model state
(many isolated sessions on one weight load, warm-resume prefix logic) and does
all token stepping and KV mutation; it speaks one JSON object per line on
stdin/stdout.

Model adapters that use a different tool spelling in prompts can call
`chat_template.format_tool_names(messages, tools, format_name=...)`. It applies
one mapping to declarations, assistant calls, and named tool results, rejects
collisions, and leaves the client’s messages and schemas untouched. The generic
server does not impose a naming convention.

The legacy JSONL protocol — `generate` / `open` / `close` / `reset` ops, the `prompt` /
`prompt_segments` prompt forms, warm-resume stats, and `generated_token_ids` — is
defined in `cpp/worker_loop.h` (the worker side, the canonical reference) and
driven by `worker_client.py` (the Python transport); stdout carries protocol JSON
only, logs go to stderr. On POSIX, the server also passes a private inherited
control pipe. Workers advertise it with `supports_cancel`; cancellable generation
requests carry a monotonically increasing `cancel_request_id`, and cancellation
writes that ID as one fixed 8-byte little-endian frame.

Process isolation is the reliable shape for CUDA/AOTI models: executing the model
inside a live asyncio server process can segfault (validated with Qwen3.5-MoE);
the worker is a separate process with no asyncio loop. The native control plane
uses async subprocess pipes; the legacy path does blocking I/O on executor threads.

| File | Role |
|------|------|
| `server.py` | FastAPI app, routes, serving lifespan, legacy CLI |
| `serve.py` | Native batching CLI with async lifespan-owned startup/shutdown |
| `protocol.py` | OpenAI request/response schemas |
| `chat_template.py` | messages (+tools) → prompt string |
| `worker_client.py` | Synchronous legacy worker transport |
| `multiplexed_worker_client.py` | Async request-ID transport with bounded streams and independent completion |
| `session_runtime.py` | Admission and session ordering; direct native streams or legacy streaming bridge |
| `openai_transcript.py` | OpenAI token-ID warm-resume state (fingerprints + sentinel splicing) |
| `serving_chat.py` | `/v1/chat/completions` OpenAI adapter (streaming + non-streaming, stop, tools) |
| `tool_parsers/` | Hermes/Qwen `<tool_call>` parser only |
| `cpp/worker_loop.h` | shared C++ worker JSONL protocol/session loop |

### Model workers

A model ships its own worker binary under its example (for example, a Qwen worker
constructs `Qwen35MoEEngine`) that speaks the same JSONL protocol, plus a
launcher that points this control plane at that binary via `--worker-bin`. The
dependency points one way: a model example may reuse the generic control plane;
the generic control plane never imports an example. Backend specifics
(CUDA/AOTI, Metal) stay inside the worker.

## Scope & caveats

The dedicated batching launcher supports concurrent text requests on one shared
runner, ordered persistent-session continuation, targeted in-band cancellation,
and optional prefix reuse for new sessions, retries, and prompt replacements. It
does not yet migrate Muse image or DFlash execution. The serialized-worker
limitations below describe the legacy path, not the new batching worker.

Deliberately narrow (reliability-first): Hermes/Qwen tool calling only;
unsupported sampling params are rejected, not ignored. **One worker process,
serialized execution** (one in-flight request; concurrent requests queue).
Session capacity is determined by the worker/engine — a single worker hosts many
isolated sessions on one weight load — so `--num-runners` accepts 1; extra worker
processes would each carry their own copy of the weights.

Workers that report capacity 1 serve only the anonymous scratch session (no named
`session_id`s, no warm resume). Named sessions, warm resume, and token-ID
splicing activate only when the worker's engine reports capacity > 1.

**Cancellation is cooperative at token boundaries.** On client disconnect or
async-generator close, the control plane sends the active request ID over the
out-of-band control pipe. The worker calls `LLMSession::stop()` once and keeps the
model resident when generation finishes within the grace period. A cancelled
session is marked dirty and fully reset before later reuse; its terminal response
reports `finish_reason="stop"` and `cancelled=true`, and omits
`generated_token_ids`.

`stop()` cannot interrupt an active backend call, prefill, image decoding, or
vision encoding. If the worker does not finish within the bounded grace period,
the control plane terminates, kills if necessary, and reaps it. The runtime then
fails queued and future operations without additional JSONL writes, and `/health`
returns 503 until an external supervisor restarts the server. The control plane
does not reload model weights automatically. Older and non-POSIX workers can still
serve requests but do not advertise `supports_cancel`; disconnect cancellation
therefore escalates to the same bounded process termination path.

**Warm resume needs true turn terminators surfaced as EOS/terminal token ids, not just
string stops.** The worker treats every *string* stop the same — it trims the output,
marks the session dirty, and omits `generated_token_ids` — which is correct for
user/request stops and broad content-cleanup stops (they change visible text, so the
turn is non-resumable). A clean model turn terminator is only resumable if the engine
surfaces it as a terminal/EOS **token id** (the Qwen engine adds `<|im_end|>` to
`eos_ids`, so it ends the turn before string-stop matching and stays resumable). A
backend whose terminator is only a string stop would mark every turn dirty and never
warm-resume; distinguishing resumable terminators from trim-stops in the protocol is
future work.

The legacy path has **no global (cross-session) prefix cache**; per-session append-only warm
resume is worker-side (for engines that support it), and all KV/resident state
lives inside the worker/session, never the Python control plane. Multiple workers,
weight sharing across sessions on a backend that supports it, adaptive thinking,
and multi-session subagents are future work.
