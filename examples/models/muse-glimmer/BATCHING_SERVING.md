# Muse Glimmer Batching Serving

The batching runner and multiplexed worker support MLX and CUDA autoregressive
generation with text only or with ordered images in the submitted conversation.
The Native ggml worker supports text and, with a paired vision PTN, one image.
These are opt-in entry points; the legacy runners and export defaults remain
unchanged. DFlash batching runs on MLX (text only), on Native with a draft PTN,
and on CUDA with images when exported with `--mmproj`.
CUDA specifics are in [CUDA](#cuda) below, native ones in [Native](#native).

## Export

Export with the off-graph cache ABI required by the batching runner. Include the
vision projector for image support. Replace the placeholder paths with your local
checkpoint and output paths.

```sh
python -m executorch.examples.models.muse_glimmer.export.export_solo \
  --backend mlx \
  --gguf /path/to/models/mg/model.gguf \
  --mmproj /path/to/models/mg/projector.gguf \
  --use-offgraph-kv-cache \
  --activation-dtype float16 \
  --max-prefill-chunk 512 \
  --max-vision-patches 4096 \
  --output-dir /path/to/models/mg-batching
```

This artifact supports packed batching execution and is not interchangeable with
an artifact exported for the legacy runners. The server encodes up to the
artifact's exported patch limit (4096 here) unless `--max-vision-patches` lowers
it.

Off-graph MLX export uses the checkpoint's native context limit and ignores
`--max-seq-len`, which remains a legacy export override. Nondefault values emit a
warning before checkpoint loading. Missing or invalid native context metadata is
an error. The three relevant limits are independent:

- The checkpoint's native context limit bounds token positions.
- `--max-prefill-chunk` bounds positions processed per model forward.
- The server's `--max-context` controls the runtime context/cache budget and may be
  lower than the exported limit. Exporting the full context does not allocate that
  full KV capacity at runtime.

### MLX target sampling

For MLX batching, sampled requests with no active top-k or top-p now use
Gumbel-max instead of inverse-CDF sampling, even when drafting is disabled.
Both methods sample from the same target distribution, `softmax(logits / T)`,
but the same seed can produce a different continuation than before.

Gumbel noise is keyed by request seed, token position, and token ID. With
identical target logits, the same seed and sampling settings give the same
continuation regardless of batching, prefill chunking, or whether or how many
draft tokens are proposed. Greedy target decoding and sampling with active
top-k or top-p keep their existing paths.

The DFlash exporter accepts `--backend mlx --use-offgraph-kv-cache`.
Serve that artifact with `--dflash`. MLX verification accepts a proposal when
it equals the target's draw at that position. For unfiltered sampled requests,
DFlash2 adds the same Gumbel noise to its tempered draft scores. Original
DFlash always proposes greedily, as DFlash2 does for greedy or filtered requests.
Set `--dflash-n-draft N` at startup to propose N tokens. On MLX, original DFlash uses
block size N+1; DFlash2 keeps its trained block size as described below.
Omitted or zero uses the exported maximum minus one; larger values are rejected.
Re-export older fixed-block artifacts before using this option. One updated
artifact supports different draft counts without another export. Draft tokens
have separate `[owners, block_size]` axes. Original DFlash blocks range from 2
to the exported maximum.

Both draft formats use a per-query sliding window with the official PyTorch
DFlash rule `abs(query - key) < window`, including within the draft block.

### DFlash2 on MLX and CUDA

DFlash2 GGUF drafts use the same exporter and serving flags. For example:

```sh
python -m executorch.examples.models.muse_glimmer.export.export_dflash \
  --backend mlx --use-offgraph-kv-cache \
  --target-gguf /path/to/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf \
  --draft-gguf /path/to/Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf \
  --activation-dtype bfloat16 \
  --output-dir /path/to/muse-dflash2
```

Serve the resulting artifact with the batching worker and `--dflash`. DFlash2
requires off-graph export on both backends. For CUDA, use `--backend cuda` and
`--activation-dtype bfloat16` and pass the exported `aoti_cuda_blob.ptd` to the
worker. The GGUF must explicitly set `dflash.attention.causal` to false.
Existing DFlash artifacts keep their logits ABI.

DFlash2 runs its full trained block (16 positions for this checkpoint), even
with `--dflash-n-draft 3`; this option limits the output projection and
verification to three proposals. Keeping the full block preserves its draft
conditioning; this is an execution policy, not a correctness requirement.
Unlike reference paths that shorten the draft block, this path falls back to
the target near the context limit when a full block does not fit.
Each session's convolution stays within its own block.

The artifact identifies the draft through `get_dflash_selector_top_k`: absent
or zero selects the existing DFlash logits ABI; a positive value selects
DFlash2. The exporter reads this value from the GGUF's `dflash.selector_top_k`
metadata. Renaming a model file does not change its behavior.

The shared PyTorch model computes convolution, top-k candidates, and conditional
candidate scores. DFlash2's `draft_forward` has a fifth, length-N selector input;
only its length is used to select the first N proposals. Its values are ignored.
It returns token IDs `[owners, N, K]` and float scores `[owners, N, K, K]`.
Each proposal is conditioned on the previously selected candidate. MLX walks
these rows on the host. CUDA keeps both outputs on device and passes them to
the exported `dflash2_sample` method. Only the selected token IDs return
to the host to construct the target verification step. Both backends apply the
request's sampling policy during verification, and both couple the DFlash2
proposals of unfiltered sampled requests to the target's draws: MLX as
described above, CUDA as described for CUDA DFlash below.
CUDA follows the pinned PyTorch CUDA reference's unsorted top-k order. Candidates
above the unary cutoff appear in token-ID order, followed by candidates at the
cutoff in token-ID order. A conditional-score tie selects the first maximum in
that shortlist. Re-export earlier CUDA DFlash2 artifacts to use this ordering.
If the selected DFlash2 score row contains a NaN or infinity, both backends
fail the requests in that execution batch. Other sessions can continue.

## Build

On Apple Silicon, run the Make target from the ExecuTorch checkout:

```sh
cd /path/to/executorch
make muse-glimmer-batching-mlx
```

This builds and installs the MLX dependencies, then builds
`muse_glimmer_batching_runner` and `muse_glimmer_batching_worker` in
`/path/to/executorch/cmake-out/examples/models/muse-glimmer-batching`. It does not
export a model or run tests. Use `make muse-glimmer-mlx` for the legacy runners.

### Custom CMake Builds

The Make target handles the normal configuration. For a custom build, enable
`MUSE_GLIMMER_BUILD_BATCHING` in the MG example and use an MLX-enabled ExecuTorch
installation with `EXECUTORCH_BUILD_EXTENSION_LLM` and
`EXECUTORCH_BUILD_EXTENSION_LLM_RUNNER` enabled. Set `EXECUTORCH_BUILD_MLX=ON` and
`EXECUTORCH_BUILD_CUDA=OFF` in the example configuration as well.

Optional overrides are `MUSE_GLIMMER_STB_INCLUDE_DIR` for local stb headers and
`MLX_METALLIB_PATH` when the installed package does not supply the metallib.
Preparation/materialization tests can be enabled with
`MUSE_GLIMMER_BUILD_BATCHING_TESTS=ON`, built as `muse_glimmer_batching_test`, and
run with CTest's `muse_glimmer_batching` test. Both MG build options default to
`OFF`; the tests can be built without the batching executor but still require the
MLX configuration.

## Serve

Use the worker built by the Make target and the exported model artifacts:

```sh
python -m executorch.examples.models.muse_glimmer.serving.serve_batching \
  --worker-bin /path/to/executorch/cmake-out/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker \
  --model-path /path/to/models/mg-batching/model.pte \
  --data-path /path/to/models/mg-batching/model.ptd \
  --pos-embed-path /path/to/models/mg-batching/pos_embed.bin \
  --tokenizer-path /path/to/models/mg/tokenizer.json \
  --hf-tokenizer /path/to/models/mg \
  --backend mlx \
  --max-context 16384
```

Omit `--data-path` when weights are embedded in the program. For text-only
artifacts, omit `--pos-embed-path`. The launcher uses one multiplexed worker
process and the bundled Muse chat template with the Hugging Face tokenizer. The
template preserves developer messages and assistant commentary with tool calls.
It does not fall back to a
legacy worker or DFlash.

`--hf-tokenizer` loads the Hugging Face tokenizer with transformers. Muse
Glimmer's tokenizer config names `TokenizersBackend`, which needs transformers 5
or newer; with transformers 4 the launcher refuses at startup.
Install it with `pip install 'transformers>=5'` after the serving requirements.

### Constrain ATEM tool-call framing (opt-in)

Build the worker with `-DEXECUTORCH_BUILD_LLGUIDANCE=ON` and a pinned native SDK
(see [the LLGuidance build instructions](../../../extension/llm/llguidance/README.md)).
See [Glimmer's ATEM adapter](serving/SELECTIVE_ATEM.md)
for the model protocol and the streaming contract.
Add `--tool-parser atem --constrain-atem` to `serve_batching`; keep `--dflash`
when serving a DFlash export. No model re-export is required just to add the
constraint. The grammar is not applied unless the feature is enabled. A worker that cannot enforce it is rejected at startup.

For requests with tools and `tool_choice` omitted or `auto`, the model can
still reason, write commentary, and answer normally. If it selects a tool
recipient it must produce a complete ATEM invocation naming the same tool.
A second call starts a new recipient message. `--preserve-tool-names` affects
both the prompt and the grammar. The template and worker must use the same
local tokenizer; custom templates and `ignore_eos` are not supported in this
mode. Active constrained tool names must use nonempty dot-separated segments
of ASCII letters, digits, `_` or `-`. If any name cannot be represented or two
names collide after formatting, the request returns 400 identifying the tool
in the input list; rename or remove it to use the remaining tools. No tools
are silently omitted. Requests without active tools do not use the grammar.

This constrains framing, **not** every JSON Schema rule. For example, correctly
framed calls can still contain a duplicate parameter or a value rejected by
the schema. The final parser still validates the entire call set, and a hard
cutoff or cancellation never makes an incomplete call executable. A token
budget ending partway through a valid multibyte character in a tool argument
returns `length` with no calls. Malformed argument bytes are an
`invalid_tool_output` error, not a repaired string. This option
does not add support for required or named `tool_choice` or JSON answer formats.

Send `"stream": true` for streaming responses. With selective constraints, the
worker labels committed text by channel; reasoning, commentary and answers can
stream before completion, and a visible stop suppresses further output without
publishing partial calls. If a model stop leaves an unresolved reply or tool
transition in private reasoning, earlier commentary is not a successful result:
clients must handle `invalid_tool_output` even after receiving content deltas.
A later well-formed call is not returned if the worker observed a possible
missing earlier tool call in private fenced reasoning. Run matching worker and
server versions: selective mode requires `supports_atem_atomic_tool_sets`.
An explicit stop string inside a verified tool argument is data in this mode;
only user-visible text or commentary triggers it. The ordinary raw-text stop
can truncate that same call instead. A stray dedicated MESSAGE or START in
public prose is omitted from display, not treated as a new channel. At an
eligible line start it also takes up no Markdown indentation, so a properly
closed code example does not swallow the next independently framed tool call.
If such a spelling appears, SSE can defer the ambiguous suffix until it receives the
original IDs; already-sent text is not repeated.

The following describes **unconstrained** ATEM
parsing. With `--tool-parser atem` and active tools (`tool_choice` unset or
`"auto"`), ordinary answer text streams as soon as it cannot be tool markup or
a partial control token. An explicit `stop` or `ignore_eos: true` keeps visible
text buffered until final extraction.
Enabled reasoning can still stream across a request-stop string inside an established
`to=self` body: only visible answer text can trigger a request stop. A match inside
an unfinished recipient header is provisional; it does not cancel generation.
If later framing could make a match visible, subsequent reasoning waits until the
match is resolved. Complete tool calls are delivered only after validation.
Tool names normally use Muse's qualified spelling (`lookup.lookup` for `lookup`).
`--preserve-tool-names` keeps the client's spelling in the prompt instead, including
bare names such as `lookup` and qualified names such as `catalog.lookup`; ATEM
parsing still maps an unambiguous `lookup.lookup` call back to `lookup` when only
the bare name is declared.
Malformed parameter bodies, duplicate parameters, undefined calls, and arguments
that violate their JSON Schema produce `invalid_tool_output` errors, with no tool
calls emitted. Parameters support union schemas and local JSON pointer references;
string values preserve whitespace and literal Harmony headers. Schema validation
accepts Draft 7, 2019-09, and 2020-12 (the default), including root `$id` and local
fragment references. External references, nested schema identifiers/dialect changes,
dynamic references, more than 1023 coercion alternatives, and more than 4096 expanded
schema nodes are rejected before generation with HTTP 400 `invalid_tool_schema`.
All active tool schemas must pass validation, including tools with `strict=false`
and tools the model does not call. Malformed schemas (for example, a property with
`"required": true`), Draft 4 or 6, and unknown `$schema` dialects are rejected.
Disabled tools (`tool_choice="none"`) are not validated.
Validators are compiled once per request and never fetch schemas. Install the
serving requirements, including `jsonschema` and `regex`.
Schemas without `$schema` use Draft 2020-12; legacy tuple `items` need an explicit
Draft 7 declaration, and Draft 4 boolean `exclusiveMinimum` is unsupported.
Undefined tools, invalid arguments, and exhausted output budgets return HTTP 502
`invalid_tool_output` (or an SSE error after streaming starts). SDKs may retry
these responses; clients wanting a single attempt should disable automatic retries.
Coercion preserves correlations between object alternatives and conditional schemas,
then validates the complete argument object. Declared numeric parameters also accept
spellings such as `+5`, `007`, `.5`, and `5.`; declared strings stay literal.
Before generation, the server walks every coercion alternative and declared parameter,
including map-property projections. All active tools share a 65,536-visit preflight
budget. Requests exceeding that budget return HTTP 400 `invalid_tool_schema`. The output budget also
counts actual keyword checks, nested values, and deep comparison work, and is shared across all invocations
in a response. Client `pattern` and `patternProperties` searches share a separate
100 ms regex execution budget, including annotation and property-projection searches.
Patterns are compiled and evaluated with the same timeout-capable `regex` engine,
including Unicode properties and named groups. `uniqueItems` uses bounded structural
keys rather than pairwise comparisons of objects; `enum` and `const` share this budget.
Extra parameters, large nested arguments, or multiple calls can exhaust this budget
and return `invalid_tool_output`; coercion tries at most 1024 alternatives per call.
This is validation after generation, not token-level constrained decoding.
`function.strict=true` is supported: a successful response contains only
schema-valid calls; invalid generation fails the response. This supports Muse's
strict summarizer tool. Required/named tool choice and structured response formats
remain unsupported.

The launcher waits for initial generation readiness before returning streaming
headers. Set `--streaming-preflight-timeout 1` to bound generation-readiness
waiting, including prefill, to one second. This does not bound earlier request
preparation or waiting behind another request on the same session.
Idle streams send SSE keepalive comments every 15 seconds. Admission errors
detected before headers retain their HTTP status; later session-slot rejection
before any raw model output can evict an idle session and retry, including after
headers. Other late errors are delivered as SSE errors. Keepalives indicate a live connection, not
measured prefill progress.

### OpenRouter compatibility

Start the server with `--api-dialect openrouter` for OpenRouter clients and
`--tool-parser atem` for tool calling. `/v1/models` reports the configured
`context_length`; clients must consume that value or configure their context
budget explicitly. The server does not configure client-side compaction.

The OpenRouter usage format includes usage once on the terminal finish chunk.
The installed Muse provider stops reading at that chunk, so a later usage-only
chunk would be lost. The default `openai` format keeps the separate usage-only
chunk. Both formats honor `stream_options.include_usage`.
The `openrouter` mode also supplies the error metadata and message counts Muse
needs for reactive context-overflow recovery, including worker-detected overflow
when using an updated native worker. Worker counts include image positions and
numeric BOS. Image prompts bypass Python token-count preflight so only the
worker publishes their image-expanded count; older unstructured worker errors
cannot provide recovery counts.
Counts describe the input prompt and
its available budget after reserving completion space; metadata retains the full
model window. A completion reservation consuming the entire window cannot be
fixed by compacting input: diagnostic metadata remains, but the message does not
match Muse's recoverable prompt-budget format. With no explicit `max_tokens`,
the server reserves one output token; Muse applies its own compaction margin.

The model adapter qualifies each declared flat tool name as `name.name` in the
prompt and maps that exact alias back to the original name in responses. Dotted
names stay unchanged; colliding aliases are rejected. This mapping is local to
the Muse model adapter and only accepts declared tools. OpenRouter
`reasoning: {"effort": "low"}`, top-level `reasoning_effort`, and the
`reasoning_effort` or `reasoning_strength` chat template kwargs must agree and
are passed to the template as both `reasoning_effort` and `reasoning_strength`;
null values are ignored.
Both launchers accept `low`, `medium`, and `high` by default. For a template
that supports other levels, list every accepted level with
`--reasoning-efforts`, for example `--reasoning-efforts low,medium,high,xhigh`.

Streaming intentionally differs from the legacy buffered fallback for incomplete
`<|` headers, which are suppressed at EOF; bare `to=` suffixes remain literal text
unless a complete addressed header resolves them. Streaming also removes known
control tokens inside reasoning and omits separators for control-only bodies.

Image requests use the OpenAI `image_url` content part with an inline base64 JPEG
or PNG data URL. The batching server accepts up to eight images across the full
submitted history, not eight new images per turn. For example, keep the original
image in the first user message and include the two tool-produced crops in the
follow-up history. Each image is encoded independently at its own position;
native prompt preparation frames each image's patch run with `<|image_start|>`
and `<|image_end|>` across both HTTP and native runner entry points, matching
the Hugging Face processor (only the patch positions receive vision embeddings).
Resubmit all images inline; a session ID is not a reference to omitted images.
Remote URLs, file paths, and `detail` are not supported. The legacy non-batching
server remains single-image.

### Limits

- `--max-sessions`, `--max-inflight-requests`, and `--max-decode-sequences` default
  to 4. They control session capacity, request admission, and decode batch size
  separately. Set all three according to available memory and desired concurrency.
- `--max-inflight-requests` accepts positive signed-32-bit integers without a
  build-time concurrency ceiling. The worker advertises its capacity to the client.
- The batching HTTP launcher accepts up to `--max-inflight-requests` plus
  `--max-queued-requests` outstanding chat requests, including incomplete uploads.
  The queue bound defaults to the in-flight limit. With defaults, four complete
  requests can run and four more can wait. Further arrivals receive HTTP 429
  (`capacity_exhausted`, `Retry-After: 1`) before the server reads their bodies.
  Set `--max-queued-requests 0` for no extra waiting capacity.
- Uploads do not reserve execution slots. Each chat body must fit
  `--max-request-bytes` (413 otherwise) and finish uploading within
  `--upload-timeout` seconds (default 60; 408 otherwise). Completed uploads
  compete FIFO for execution. The upload deadline does not limit queue wait,
  generation, or streaming. A slot stays occupied through response cleanup.
- The queue is per server process, has no wait timeout, and applies only to
  `POST /v1/chat/completions`. It does not add native slots. Session operations
  bypass the queue but share native capacity; those operations, unsettled
  cancellations, or exhausted named sessions can still cause a chat request to
  receive 429 after admission.
- `--max-context` must be greater than 1, fit a signed 32-bit integer, and be
  supported by the exported model.
- `--max-vision-patches` defaults to the artifact's exported limit (the export CLI
  `--max-vision-patches`, 16384 by default; at most 4096 on
  [Native](#native)); 0 also selects it. An explicit cap accepts 4 through
  2147483647; the worker clips it to the artifact's capacity and complete
  four-patch groups. One image can take up to a quarter of the cap
  in context positions, which count toward `--max-context`;
  `--max-vision-patches 4096` limits it to 1024. Lower caps reduce vision
  compute and memory at the cost of image detail.
- `--max-image-bytes` is 1 byte through 20 MiB (default 20 MiB). It bounds the
  combined JPEG, PNG and MP4 files after base64 decoding. The worker counts
  images and both resized frames in each sampled pair against a shared 16 Mi-pixel
  budget. Visual embeddings, timestamps and text must fit the model context.
- `--max-request-bytes` is positive and at most 32 MiB (default 32 MiB), including
  JSONL framing and the newline. It must be at least
  `4 * ceil(max_image_bytes / 3) + 1024`; lower both limits together when needed.
- Output frames have a separate fixed 1 MiB limit. BOS/EOS IDs must fit unsigned
  64-bit integers.

The base64/framing check does not guarantee that an arbitrarily long text history
fits. Whole-frame, decoded-pixel, vision-patch, and model context limits still
apply. Text/image prefix snapshots are opt-in via `--prefix-cache-entries`
(default 0).

## Session Behavior

With prefix caching enabled, `--prefix-checkpoint-prompt-end initial` (the default)
captures the prompt end of each request that creates a session, including every
anonymous request. `--prefix-checkpoint-prompt-end every` captures the prompt end of
every request, including tool-result continuations and replacements. It requires
`--prefix-cache-entries > 0` and cannot be combined with a nonzero
`--prefix-checkpoint-interval`, whose serialized capture lane would drop prompt ends
while another checkpoint is pending. Capture is best effort. Without periodic
checkpoints, a prompt end already in the cache is refreshed instead of cloned again,
and a snapshot becomes reusable and frees its capture slot at the source request's
first output after the clone completes, or when the request finishes.

A snapshot only helps a request whose prompt starts with the same tokens. The server
splices each named session's generated tokens, including reasoning, into its earlier
assistant turns, so `every` mainly helps that session after a turn that was
cancelled, cut short by a stop string, or failed. The retry or next turn then reuses
that turn's prompt if the interruption came after its first output token, and
otherwise the previous turn's prompt, instead of only the opening prompt that
`initial` keeps. Other sessions, anonymous requests, and sessions whose transcript
cache was cleared render those turns as text, and earlier reasoning is rendered only
when the client echoes `reasoning_content`. Such requests usually match that
session's snapshots only up to the first assistant turn, which `initial` already
keeps.

All snapshots share the bounded cache and global LRU, and with `every` each captured
turn takes an entry, so new turns can evict earlier prompts. On MLX, snapshots share
no KV storage: each keeps the source's whole KV buffers, including growth slack and
full sliding-window buffers, and the source's next decode step copies them, so
memory grows with the number and length of retained snapshots. Use fewer entries with `every` at long contexts, and measure
memory, capture overhead, and reuse before enabling it. An explicit
`--prefix-capture-slots` below request concurrency can leave replacements and
retries without a row under `every`, so they prefill cold. Retained snapshots are
shared by all clients, and `cached_tokens` reports matches, so enable prefix caching
only when clients trust each other.

- Named sessions persist by default. `--evict-idle-sessions` allows the server to
  close the least recently used idle session when logical session slots are exhausted, clearing
  its transcript cache as well. A session is protected once a request holds or
  waits for its session lock. While a follow-up is in the HTTP admission queue,
  its idle session can still be evicted. The server recreates it from the full
  history supplied by the client.
  This opt-in policy also allows anonymous requests to evict named idle sessions;
  the anonymous request releases its temporary slot when it finishes. If all
  slots are active, capacity errors still apply. Request/queue overload does not
  trigger eviction. Streaming and non-streaming requests both confirm a new
  named session on the first raw output or successful terminal response.
- Generated-token replay is bound to preceding history as well as the assistant
  response. Compaction or edited earlier messages invalidate affected records,
  preventing an identical visible answer from restoring another turn's reasoning.
- Text and image prompts use the shared prefix-reuse path. Image rows count as
  decoder positions; matching uses token IDs and an image-content digest with
  content-relative row offsets, not patch token IDs alone.
- Resubmit the complete history, including the image, on every turn. A clean
  named session whose history is an exact prefix reuses its KV and executes only
  the remaining prepared suffix. Pending generated tokens are handled by Runner.
- Opt-in snapshots can also reuse mixed prefixes across requests. Existing
  policies remain: equal, shorter, mismatched, or dirty named histories replay;
  snapshots leave at least one fresh prompt position to execute.
- On Native GPU devices, a reused prefix leaves a smaller step than a cold
  prefill (a full hit executes the last prompt position alone), and the GPU
  backend can pick other kernels for it, so greedy output can differ from a cold
  run near ties. For evaluations that compare outputs exactly, set
  `--prefix-cache-entries 0` and omit `session_id` so every prompt prefills cold.
- Omitting an earlier image changes the supplied context; serving does not
  implicitly retain omitted image or text history.
- Metadata, options, and prompt preparation are validated before context
  replacement. A later engine or vision failure does not restore replaced state
  and follows the shared batching failure contract: a runtime vision-encode error
  fails every request in that execution batch, including text-only requests.
- Vision encoding runs inside `execute()`. Cancelling an image request does not
  interrupt that encoding or immediately unblock co-batched text requests.

## Implementation

`MuseGlimmerMLXExecutor` implements `batching::Executor` directly and owns model
execution, MLX cache/sequence state, packing, sampling, and embedding
materialization. The worker reuses the shared batching, serving, and multiplexed
transport infrastructure.

After admission, the control thread builds ordered `PromptInput` segments.
For a prompt containing video, one background thread per video-capable
runtime handles model preparation, including MP4 decode, resizing, timestamp
text and prefix identity. Video prompts share the existing request and
pending-operation limits. They run one at a time, and a later operation on
the same session waits for preparation to finish. A close or reset cancels
earlier preparation and waits for terminal delivery. Unrelated text and image
requests can progress while a video decodes, subject to admission capacity.

The control thread still handles text-only and image-only preparation,
session state and cache decisions. Tokenizer encode calls are serialized.
Image identity hashes decoded RGB, dimensions and the computed vision grid.
Video identity also includes the second frame of each pair.

Vision encoding, text embeddings, and decoder calls run on the engine thread,
so vision encoding delays other co-batched requests. Prepared image inputs are
validated once at construction. Suffix views share the same backing and lazy
image embeddings, including views created after encoding. Decoded RGB is released
after validated embeddings are cached; failed encoding retains it for retry.

KV-prefix reuse is not a cross-request image-embedding cache. Independently
prepared requests retain independent backing. If the uncached suffix skips the
image entirely, it needs no vision encoding; if it intersects the image, that
backing may still encode the full image before selecting the remaining rows.
Prefix identity does not retain RGB or embedding buffers.

## CUDA

The CUDA worker builds `CudaExecutor` through `CudaExecutorConfig` under the same
serving runtime, prefix cache, scheduler and launcher. Export with the off-graph
cache, which on CUDA writes the batching methods: static `forward_{N}` (each
captured into a CUDA graph), a dynamic `forward_others` for wider steps, and
device samplers. Without `--use-offgraph-kv-cache` CUDA keeps its in-graph
prefill and decode export.

**Re-export existing CUDA batched-sequence models** (`--kv-layout sequence`)
when updating the runtime: the compiled `seq_info` buffer now has five fields
instead of four. Export a new `.pte` and its matching `.ptd` together. The CUDA
cell layout is unaffected.

```sh
python -m executorch.examples.models.muse_glimmer.export.export_solo \
  --backend cuda \
  --gguf /path/to/models/mg/model.gguf \
  --use-offgraph-kv-cache \
  --output-dir /path/to/models/mg-batching-cuda
```

`--forward-sizes` (default `1,2,4,8,16,32,64`), `--max-step-tokens` (default
4096) and `--max-cells` (default 65536) size the methods and the shared KV
pool; `--logits` samples on the host instead. Add `--mmproj` for images: the
token forwards are unchanged, and the artifact gains `vision_encoder`,
`embed_text` and a dynamic `forward_from_embeddings` over the same cache, which
runs the prefill steps that carry visual embeddings. For inline MP4 and mixed
requests, see [Glimmer 1.5 video](README.md#serve-glimmer-15-video-on-mlx-or-cuda)
for the shared export and optional FFmpeg build.

Build with `make muse-glimmer-batching-cuda` on Linux, then serve:

```sh
python -m executorch.examples.models.muse_glimmer.serving.serve_batching \
  --backend cuda \
  --worker-bin /path/to/executorch/cmake-out/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker \
  --model-path /path/to/models/mg-batching-cuda/model.pte \
  --data-path /path/to/models/mg-batching-cuda/aoti_cuda_blob.ptd \
  --tokenizer-path /path/to/models/mg/tokenizer.json \
  --hf-tokenizer /path/to/models/mg \
  --max-context 8192
```

`--data-path` is required. Image artifacts read `pos_embed.bin` beside
`model.pte`, or `--pos-embed-path`. Every resident session reserves `--max-context` cells of the
pool: requests, `--prefix-cache-entries` snapshots, and the resolved number of
capture slots when snapshots are enabled. `--prefix-capture-slots 0` (the default)
matches request concurrency, including with `--prefix-checkpoint-prompt-end every`;
periodic checkpoints cap the automatic count at two; a positive value sets an
explicit limit. Their total reservation must leave one
cell for padded writes within the exported `--max-cells`. More capture slots
reduce the context available per session in the native worker's automatic
context mode. This Python launcher requires an explicit `--max-context`;
reduce the context or slot counts if they do not fit.
The cell pool tracks at most 64 resident sessions. Unlike on MLX, prefix snapshots
clone a session's cells by reference, sharing the prompt's KV rather than copying it.

For CUDA batched-sequence exports, automatic KV column compaction is on by
default after 500 ms of inactivity when occupancy is low. It preserves open
sessions, including those with packed q4 KV.
To disable automatic compaction, pass `--kv-column-compaction-delay-ms=-1` to
the Python launcher, `--kv_column_compaction_delay_ms=-1` to the worker directly,
or `std::nullopt` in the C++ configuration. A burst after compaction may
regrow the cache, copying live KV history and recapturing CUDA graphs.

For DFlash or DFlash2, export the tapped target and packed draft with
`export_dflash --backend cuda --use-offgraph-kv-cache` (add `--draft-max-cells`
and `--max-draft-owners`), then add `--dflash` to the serve command above. The
CUDA verifier accepts 2 to D - 1 proposals for a trained block of size D.
Original DFlash can run static decode drafts in CUDA graphs. DFlash2 uses the
dynamic draft method so the output projection can select the requested prefix.

The CUDA DFlash adapter keeps the target's tapped hidden rows on the device, one
BF16 row of `n_target_layers × hidden` values per token (65 KiB for the 30B
DFlash2 target). Each session holds the rows its draft has not consumed: at
most one fresh context, which equals the exported `--max-step-tokens`, except
near the context limit. That is about 260 MiB per session for the 30B target
with 4,096-token steps; the storage grows by doubling, so a session can reserve
up to twice that before its first speculation, and once speculation consumes a
prompt's rows the session shrinks back to one block and a row. Prefix snapshots
and capture slots are clones that never speculate, so each keeps up to one
fresh context of rows until it is evicted. Two staging buffers per worker come
on top: one target slice's rows with the pending rows of every session in it,
at most `--max-step-tokens` rows plus one fresh context per session, and one
packed draft context of at most `--max-step-tokens` rows plus one block per
`--max-draft-owners`. They grow on demand by doubling and keep their capacity,
so budget up to twice those rows.

Verification accepts a proposal when it equals the target's draw at that
position. For a sampled request without top-k or top-p, every target token
derives from Gumbel noise keyed by the request's seed and position, including
target tokens sampled outside verification. A seed therefore produces
different tokens than with artifacts exported without `dflash_verify_gumbel`,
which keep rejection sampling. The tokens follow the target distribution and,
up to numerical differences in the target logits, do not depend on batching
or the draft count. For such requests DFlash2 adds the same noise to its
tempered draft scores, so acceptance improves when the draft's tempered
distribution tracks the target's. Original DFlash, which predicts each row
without the previous proposal, always proposes greedily, as DFlash2 does for
other requests. Each new method serves every temperature, as the solo
sampler's `sample` method does: new artifacts add `dflash_verify_gumbel` and
`dflash_target_sample`, and new DFlash2 artifacts export `dflash2_sample`
instead of `dflash2_sample_argmax`. As the solo sampler keeps `sample_argmax`,
new artifacts also export `dflash_verify_argmax`, which verifies greedy owners
without computing the Gumbel noise; Gumbel artifacts exported without it
verify them with `dflash_verify_gumbel` at zero temperature. They need a
runtime that knows these methods; the runtime still loads older artifacts.

ATEM tool intent must start a line outside Markdown code or immediately follow a
tool recipient header. User-directed examples and quoted markers remain content.
Once a recipient is established, a subsequent header changes the recipient only
after `<|eom|>` or `<|eot|>` and optional whitespace. A quoted header inside an
ongoing message remains literal content, including when a real tool call follows
the terminated message. Fenced examples retain their controls, including end
markers. An unclosed fence keeps subsequent headers literal; a tool call after
such a fence is deliberately not executed. Unexpected text between an end marker
and the next header also keeps the existing recipient, so text after a malformed
self-to-user transition may remain hidden reasoning. Conversely, a rejected
`to=self` header inside a visible message stays literal visible text, even when
reasoning is hidden: visibility controls filter accepted reasoning channels,
not header-like strings quoted in ordinary content. The rule applies to buffered
and streamed responses.
An invocation truncated by length or a request stop suppresses the entire
incomplete call set and ends with `finish_reason=length` or `stop`, respectively;
malformed completed calls still return
`invalid_tool_output`. Streaming may already have delivered text or reasoning
before that error. Tool calls are emitted only after the whole call set passes
validation. If only reasoning whitespace differs, the client keeps the spacing
already sent and that turn's generated token IDs are not reused. A mismatch in
visible text or in the reasoning words ends the stream with `stream_parse_error`
and `[DONE]`, without a success finish reason or a recorded turn.

Empty reasoning options, null `exclude`/`enabled`, and `enabled=true` are no-ops. `effort` accepts the
configured levels described above, and `exclude` controls response visibility. Disabling reasoning
generation or unsupported reasoning keys returns an explicit parameter error.
`include_reasoning` is a visibility alias available with both `--api-dialect`
settings; contradictory visibility controls fail before generation. Reasoning
usage is reported as `completion_tokens_details.reasoning_tokens` from exact
generated IDs even when reasoning is hidden. When the worker omits those IDs
(for example, a stop-trimmed turn), the breakdown is omitted.

The shared API rejects non-null `thinking_token_budget`, `grammar`, `stop_regex`,
`cache_salt`, vLLM `guided_json`/`guided_regex`/`guided_choice`/`guided_grammar`/
`structured_outputs`, and SGLang `regex`/`ebnf` with `400 unsupported_parameter`.
Explicit defaults `add_generation_prompt=true` and `continue_final_message=false`
are accepted; other non-null values are rejected. Cache partitioning by salt is
not implemented.

Native workers always report `matched_stop`: a removed string stop or null for
EOS/length/cancellation. Request stops take precedence over template stops at the
same position. Older workers that omit the field cannot distinguish EOS from a
removed request stop; with request stops configured, incomplete blocks are
conservatively treated as cutoffs. Completed malformed blocks still fail.

Fence delimiters are checked as complete lines: backtick opening info strings
cannot contain backticks, and closing runs allow only trailing whitespace. A
Harmony message terminator (`<|eom|>` or `<|eot|>`) can also end a delimiter line.
Streaming waits for a pending delimiter line to resolve before interpreting its
headers. ATEM parameter values retain their literal controls and headers even
when tools are disabled. Native EOS and explicit request stops still terminate
generation, including inside examples. Valid unfinished ATEM names and parameter
values remain buffered until their delimiters arrive or generation ends; their
accumulated prefixes are not rescanned. Bare tag mentions that cannot match an
ATEM opening tag are emitted as ordinary text.
With `ignore_eos`, reasoning-token details are omitted
because the generated IDs can contain hidden post-EOS text; total completion
usage still includes all generated tokens.

## Native

The native worker serves a `.ptn` on the native backend's ggml engine, on the
CPU or a GPU backend ggml was built with, under the same serving
runtime, prefix cache, scheduler and launcher. Export the Hugging Face model
from its GGUF with the off-graph cache and selected logits; the package
carries the sliding windows and context length:

```sh
python -m executorch.backends.native.examples.hf_llm.export_hf_llm \
  --model /path/to/models/mg-hf \
  --gguf /path/to/models/mg/model.gguf \
  --offgraph_cache --logits_to_keep selected \
  --output /path/to/models/mg-native/model.ptn
```

`--model` names the Hugging Face `meta-models/Muse-Glimmer-30B` directory for
its config and tokenizer, which needs a transformers release with Muse Glimmer.
The native engine needs the `backends/native/third-party/llama.cpp` submodule,
and libzip and nlohmann_json installed (`brew install libzip nlohmann-json` on
macOS). Build with `make muse-glimmer-batching-native`, which builds ggml's CPU
backend and, on Apple, Metal. Then serve, adding `--native-device gpu` for
Metal:

```sh
python -m executorch.examples.models.muse_glimmer.serving.serve_batching \
  --backend native \
  --worker-bin /path/to/executorch/cmake-out/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker \
  --model-path /path/to/models/mg-native/model.ptn \
  --tokenizer-path /path/to/models/mg-hf/tokenizer.json \
  --hf-tokenizer /path/to/models/mg-hf \
  --max-context 8192
```

To serve an image, export the base and the vision PTN from the same model. For
a model with a vision config, `export_hf_llm` also writes the `token_embedding`
and `text_decoder` methods image prompts run; the worker refuses a vision PTN
paired with a base without them:

```sh
python -m executorch.backends.native.examples.hf_llm.export_hf_llm \
  --model meta-models/Muse-Glimmer-30B \
  --gguf /path/to/models/mg/model.gguf \
  --offgraph_cache --logits_to_keep selected --max_seq_length 512 \
  --output /path/to/models/mg-native/model.ptn
python -m executorch.backends.native.examples.hf_llm.export_image_encoder \
  --model meta-models/Muse-Glimmer-30B \
  --mmproj /path/to/models/mg/mmproj-Muse-Glimmer-30B-Q4_K_M.gguf \
  --output /path/to/models/mg-native/vision.ptn
```

Then pass `--native-vision-ptn` to the launcher; it refuses a vision PTN whose
recorded source differs from the base's
([details](README.md#start-the-batching-server)). Both exporters record the
SHA-256 of the `config.json` they load, so export the base and the vision PTN
from the same model config and revision: any edit to `config.json` between the
two exports, even to a field the vision PTN does not use, makes the launcher
refuse the pair.
Native encodes at most 4096 patches an image, whatever the vision PTN's bound
and `--max-vision-patches` allow, and logs its limit at startup.
Native accepts one image per prompt, and image prompts reuse prefixes as text
prompts do ([Session Behavior](#session-behavior)): a named session whose next
request extends its history continues from its resident KV, and opt-in
snapshots (`--prefix-cache-entries`) let other requests reuse a matching prefix.
This reuses KV, not vision embeddings: a request whose text before the image
differs starts a new prefix and encodes the same image again. The launcher
verifies the exact files; callers launching the worker directly must verify the
base, vision and tokenizer hashes themselves.

Sessions are sequences of the engine's cell cache: a batch puts several in one
forward, and prefix snapshots clone a session's cells rather than copy them.
The target pool can hold `--max-context` cells for each resident session
(`--max-sessions`, `--prefix-cache-entries` snapshots and capture slots).
By default (`--offgraph_initial_capacity=-1`), its storage grows as needed.
A direct Native worker run can pass a positive `--offgraph_initial_capacity`
to reserve that many rows at startup, up to the pool's capacity. Setting it
to capacity avoids later copies but uses more memory up front. The worker
refuses startup if this allocation fails; it does not retry with fewer rows.
`--max-context` must fit the package's exported context length. The Native worker reads its weights from
its `.ptn`: `--pos-embed-path` and `--data-path` are
rejected. `--native-device` picks `cpu` (default) or
`gpu`, and `--native-kv-dtype` stores the cache as `fp16` on a GPU and
`fp32` on the CPU (`auto`, the default), or as `fp32` or `fp16`.
`--native-cpu-threads` sets the Native context's CPU thread count (0 keeps
the engine default). For testing, the worker's
`--native_f32_attention_kv_for_testing` requires F32 inputs to off-graph
attention. ggml supports this on CPU with an FP32 cache; it rejects a
request on GPU or with an FP16 cache. It changes neither cache storage nor
accumulation precision.

When ggml is built to load its backends at runtime (`GGML_BACKEND_DL`), the
worker loads them from its own directory, never the working directory.
ExecuTorch's install puts the modules in `bin/`, and this project's
`cmake --install` installs the worker there too. Install ExecuTorch into the
same prefix first. A direct worker run can override the directory with
`--backend_dir`. With `--backend=native --native_list_devices`, the worker
prints one schema-1 JSON line and exits nonzero if no CPU device loaded.
`devices` lists the ggml devices. Each reports its `gpu_index` (`-1` if not
selectable as a GPU), its selector `id` (for example `cpu` or `cuda:0`), and
its backend-reported `device_id` (empty if unavailable). Pass a selector
`id`, not `device_id`, to `serve_batching --native-device` or the worker's
`--native_device`. For AMD, build the native ggml engine with `GGML_HIP=ON` and
`GPU_TARGETS` set to your device architecture (for example `gfx942` for MI300X).
Use the ROCm selector from the device report. A missing device is an error, not
permission to fall back to CPU.

For selective ATEM decoding, build the worker with the [pinned LLGuidance
SDK](../../../extension/llm/llguidance/README.md) and add these flags to the
native serving command above:

```sh
--native-device rocm:0 --tool-parser atem --constrain-atem
```

This uses the existing target PTN and stock tokenizer. The ggml HIP backend
runs the model; sampling and masking of its selected logits happen on the host.
To speculate, also pass `--dflash --dflash-draft /path/to/dflash2.ptn` with
the target's matching draft. Neither an AOTI `.pte` nor an external CUDA data
file is used.

`--dflash` speculates with a DFlash or DFlash2 draft, which the native
backend loads from its own package, exported for this `.ptn`:

```sh
python -m executorch.backends.native.examples.hf_llm.export_dflash \
  --draft_gguf /path/to/models/mg-dflash/draft.gguf \
  --target_ptn /path/to/models/mg-native/model.ptn \
  --output /path/to/models/mg-native/draft.ptn
```

Serve it by adding `--dflash --dflash-draft /path/to/models/mg-native/draft.ptn`.
The draft package sets the block size, candidates, taps and mask token, and
`--dflash-n-draft` 0 (the default) drafts a block less one token. Drafts are
greedy, and requests with a temperature speculate too: a draft token is kept
while the `.ptn`'s own seeded draw at its position equals it. Requests
produce the tokens the `.ptn` produces alone for their seed, except for rare
flips where two tokens nearly tie.
Drafting on the CPU can be slower than decoding alone, so the CPU device also
needs `--dflash-on-cpu`. For diagnosis, `--dflash-stats` prints to the
worker's stderr, for each generation that produces output, as it ends, its
draft tokens proposed and accepted, its verify steps and the running totals. The worker exits at startup, naming the check, for a
draft that is missing or does not pair with the `.ptn`.
