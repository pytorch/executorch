# Muse Glimmer Batching Serving

The batching runner and multiplexed worker support MLX and CUDA autoregressive
generation with text only or text plus one image across the submitted
conversation. They are opt-in entry points; the
legacy runners and export defaults remain unchanged. DFlash batching runs on MLX
(text only) and CUDA, which also serves images when exported with `--mmproj`.
CUDA specifics are in [CUDA](#cuda) below.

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
an artifact exported for the legacy runners.

Off-graph MLX export uses the checkpoint's native context limit and ignores
`--max-seq-len`, which remains a legacy export override. Nondefault values emit a
warning before checkpoint loading. Missing or invalid native context metadata is
an error. The three relevant limits are independent:

- The checkpoint's native context limit bounds token positions.
- `--max-prefill-chunk` bounds positions processed per model forward.
- The server's `--max-context` controls the runtime context/cache budget and may be
  lower than the exported limit. Exporting the full context does not allocate that
  full KV capacity at runtime.

The DFlash exporter accepts `--backend mlx --use-offgraph-kv-cache`.
Serve that artifact with `--dflash`. Draft proposals are always greedy;
temperature, top-p, and top-k apply only to the target distribution.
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
the exported `dflash2_sample_argmax` method. Only the selected token IDs return
to the host to construct the target verification step. Both backends use greedy
draft proposals and apply the request's sampling policy during verification.
CUDA follows the pinned PyTorch CUDA reference's unsorted top-k order. Candidates
above the unary cutoff appear in token-ID order, followed by candidates at the
cutoff in token-ID order. A conditional-score tie selects the first maximum in
that shortlist. Re-export earlier CUDA DFlash2 artifacts to use this ordering.
If the selected DFlash2 score row contains a NaN or infinity, both backends
fail the requests in that execution batch. Other sessions can continue.

### PairTree DFlash2 on CUDA

Serial DFlash2 verifies one chain of N proposals per session. PairTree DFlash2
verifies a bounded tree per greedy session instead: from the same DFlash2
draft call, it keeps the B most likely proposal prefixes, at most N deep, and
the target checks every node in one forward with each node attending only its
own ancestors. The session commits the longest prefix the target's own greedy
tokens follow, plus the target's next token, so the output is the target's
greedy continuation, as with Serial DFlash2. The tree follows the PairTree
reference builder (`dflash2_pairwise_k16`): prefixes are ranked by the retained
unary candidate mass plus the selector's pairwise log-softmax.

Export with `--dflash2-pairtree` to use it. The program then has a second
draft method, `draft_forward_pairtree`, which returns what `draft_forward`
returns plus what PairTree reads: the candidates' unary logits and the
full-vocabulary logsumexp. `draft_forward` itself is the same program as
without the flag, and both methods share the draft's weights, which the
`.ptd` stores once. A round's trees must fit one static target forward,
capped at 256 rows: for every session of a full round to get B nodes, add a
forward size of at least `--max-draft-owners` x (B + 1) tokens. A static
forward returns FP32 logits for every row (256 x the 202,048-token vocabulary
x 4 bytes is about 200 MB) and each added size captures its own CUDA graph, so
add only the sizes you need:

```sh
python -m executorch.examples.models.muse_glimmer.export.export_dflash \
  --backend cuda --use-offgraph-kv-cache --activation-dtype bfloat16 \
  --target-gguf /path/to/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf \
  --draft-gguf /path/to/Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf \
  --forward-sizes 1,2,4,8,16,32,64 --dflash2-pairtree \
  --output-dir /path/to/muse-dflash2-pairtree
```

A worker started with `--dflash` on such a program runs PairTree DFlash2 with
a default budget per session and round: B = 31 when it decodes one sequence
at a time (`--max_decode_sequences 1` or `--max_sessions 1`) and B = 15
otherwise. A CUDA round holds at most four sessions (`--max-draft-owners`),
and four trees of 15 nodes verify the 64 rows Serial DFlash2 with 15
proposals does; wider verifies, such as 128 rows at B = 31, cost much more per
row on the 30B export. The default never exceeds the widest static forward.
`--dflash_tree_budget B` (the Python launcher: `--dflash-tree-budget B`) sets
the budget instead, and 0 runs Serial DFlash2; startup fails when B + 1
exceeds the widest static target forward, the program lacks
`draft_forward_pairtree`, or the target uses the sequence KV layout. Rounds
with several sessions share that forward: each session's tree gets at most
`widest / sessions - 1` nodes. `--dflash-n-draft` still sets the depth. The
worker prints the mode, the budget and why to stderr once at startup, and a
refusal's reason with its error; `CudaDFlashStats::tree_budget` reports the
budget too (0 for Serial DFlash2).

To keep Serial DFlash2 on a `--dflash2-pairtree` program, pass
`--dflash_serial_only` (launcher: `--dflash-serial-only`) or a zero tree
budget; the launcher leaves the budget unset unless given. Either way the
worker never loads `draft_forward_pairtree` and runs the same methods, rounds
and KV-cache steps as on the program exported without the flag. Its tokens
are bit-identical to that program's when both were exported with the same
kernel picks, since the export times kernel variants on the device (see
`tests/README.md`). `--dflash_serial_only` refuses a nonzero tree budget. A
program without `draft_forward_pairtree` always runs Serial DFlash2, and only
an explicit nonzero budget makes it fail.

Sampled sessions (temperature > 0) share the round: a round with a greedy
session drafts every session with one `draft_forward_pairtree` call and
verifies them in one target forward. A sampled session's tree is the chain
Serial DFlash2 would verify, with its full `proposals + 1` rows, picked from
the same candidate ids and scores, accepted by Serial DFlash2's rule with the
same positional draws, and committed as that chain. Its tokens are therefore
Serial DFlash2's whenever its logits are, and its output distribution is
Serial DFlash2's either way. Owners keep Serial DFlash2's row order, so with
full trees every owner's rows and the forward's width are Serial DFlash2's:
that needs B equal to the proposals N (the default B = 15 with N = 15, the
export's default or `--dflash-n-draft 15`) and a widest static forward of at
least the round's owners x (N + 1). The logits stay bit-identical while the
caches' layouts do too; a shorter tree changes the rows, and a greedy session
that commits a different path places later steps in other cells, either of
which can change them by rounding. Greedy sessions share the rows the chains
leave, each getting a root and at least one node, or the round closes. A round
of sampled sessions only runs Serial DFlash2 with `draft_forward`. If the tree
builder refuses one greedy session's candidate table (a non-finite value, for
example), that whole round runs Serial DFlash2, which reports a non-finite
selected row as it always does. `CudaDFlashStats` counts greedy tree cycles
(`tree_cycles`) and greedy cycles that fell back (`tree_fallback_cycles`,
every greedy session of such a round); sampled sessions count in neither; for
a tree, `proposed` counts its nodes and a bonus is an accepted path that ends
at a leaf.

### PairTree DFlash2 on MLX

The MLX export takes the same flag: `--backend mlx --use-offgraph-kv-cache
--dflash2-pairtree` adds `draft_forward_pairtree`, and the `.pte` stores the
draft's weights once (about 0.1 MB more for the 30B export). A worker started
with `--dflash` on it runs PairTree DFlash2 at B = 15, or at
`--dflash_tree_budget B`; `--dflash_serial_only` and budget 0 behave as on
CUDA, and the worker prints the mode the same way. Serial-only on the 30B
export matched Serial DFlash2 on a separately exported plain program bit for
bit. The MLX target forward is dynamic, so no forward sizes are needed; a
round's trees and chains share at most 256 rows and the exported prefill
width.

MLX rounds mix greedy and sampled sessions as CUDA's do: a round with a greedy
session drafts every session with one `draft_forward_pairtree` call and
verifies them in one target forward. Each sampled session's chain takes its
full `proposals + 1` rows, greedy sessions share the rows the chains leave, and
a round of sampled sessions only runs Serial DFlash2. Owners keep Serial
DFlash2's order. On MLX each session attends separately, and moving a sampled
session ahead of the greedy ones changed none of its tokens on the tiny
fixtures or the 30B export.

In PairTree mode the MLX worker runs every draft call, tree or not, through
`draft_forward_pairtree`, which drafts as `draft_forward` does, and never loads
`draft_forward`: each MLX method materializes its own constants, and the two
draft methods reference 3.5 GB each on the 30B export. Draft calls outside tree
rounds, such as rounds of sampled sessions only, then also compute the unused
logsumexp. Serial DFlash2 and serial-only load only `draft_forward`, so they
run exactly as on a plain export. A `draft_forward_pairtree` whose inputs or
outputs do not match `draft_forward` counts as absent: the default runs Serial
DFlash2, and an explicit budget fails. `MuseGlimmerMLXExecutor::stats()` counts
target forwards and, as `CudaDFlashStats` does, greedy tree cycles and greedy
cycles that fell back.

The default MLX target cache keeps one history per session. A tree step stores
its tokens after that history and attends with an explicit mask: each token
sees its history, within a sliding layer's window counted from its own tree
position, and its ancestors in the step. After the forward, the accepted path
moves next to the history and the other branches are dropped. Sessions may
interleave in a tree step, as in the cell cache. The cell layout
(`batched-cell`) runs the shared cell-cache tree step. A tree step whose
forward stops before its last layer is dropped: each of its sequences continues
from its history, and pos() reports it as before the step. The MLX caches track
the layers a step reached and drop such a step themselves on the next resolving
verb. A tree step takes one attend per cache layer, so a model with KV-shared
layers, which re-serve their donor's layer, must verify linearly
(`--dflash_tree_budget 0`).

The default budget follows the target's verify cost per row. For the 17 GB
Muse Glimmer 30B target with the DFlash2 Q4_K_M draft, one session:

| backend | hardware | verify cost, 32 vs 16 rows | default B |
|---|---|---|---|
| MLX | Apple M5 Max | about 1.4x | 15 |
| CUDA | RTX 5090 | about 1.0x | 31 |

B = 15 verifies as many rows as Serial DFlash2's 15 proposals, so on the
M5 Max its acceptance gain is not spent on a wider verify; B = 31 accepts more
but its wider verify costs more than it gains there.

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

Send `"stream": true` for streaming responses. The MG parser removes model
framing and emits `reasoning_content` and `content` incrementally. Optional ATEM
tool parsing is enabled with `--tool-parser atem`. Reasoning preceding tool calls
streams incrementally; complete calls are buffered and validated before delivery.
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
`reasoning: {"effort": "low"}` and `reasoning_effort` map to the template's
`reasoning_strength`; supported values are `low`, `medium`, and `high`.

Streaming intentionally differs from the legacy buffered fallback for incomplete
`<|` headers, which are suppressed at EOF; bare `to=` suffixes remain literal text
unless a complete addressed header resolves them. Streaming also removes known
control tokens inside reasoning and omits separators for control-only bodies.

Image requests use the OpenAI `image_url` content part with an inline base64 JPEG
or PNG data URL. Remote URLs, file paths, `detail`, and more than one image across
the entire history are rejected. Resubmit the image inline when it is part of the
submitted history; server-side image references are not supported.

### Limits

- `--max-sessions`, `--max-inflight-requests`, and `--max-decode-sequences` default
  to 4. They control session capacity, request admission, and decode batch size
  separately. Set all three according to available memory and desired concurrency.
- `--max-inflight-requests` accepts positive signed-32-bit integers without a
  build-time concurrency ceiling. The worker advertises its capacity to the client.
- `--max-context` must be greater than 1, fit a signed 32-bit integer, and be
  supported by the exported model.
- `--max-vision-patches` defaults to 4096, versus the export CLI default of 16384.
  It accepts 4 through 2147483647; the worker clips to the artifact's capacity and
  complete four-patch groups. Higher caps can improve image detail at the cost of
  more vision compute and memory; lower caps can reduce image quality.
- `--max-image-bytes` is 1 byte through 20 MiB (default 20 MiB), measured on the
  compressed image after base64 decoding, not on decoded pixels.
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
  its transcript cache as well. Active requests and queued users of a session are
  protected. Resubmitting an evicted session with full history recreates it.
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

CPU source decoding and model preparation run after admission on the control
thread. The source adapter produces ordered `PromptInput` segments; the
runtime-owned MG model preparer tokenizes text, expands image rows, and supplies
prepared backing and prefix identity. Image identity hashes decoded RGB,
dimensions, and the computed vision grid within one immutable model runtime.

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
runs only the prefill steps that carry an image.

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

For DFlash or DFlash2, export the tapped target and packed draft with
`export_dflash --backend cuda --use-offgraph-kv-cache` (add `--draft-max-cells`
and `--max-draft-owners`), then add `--dflash` to the serve command above. The
CUDA verifier accepts 2 to D - 1 proposals for a trained block of size D.
Original DFlash can run static decode drafts in CUDA graphs. DFlash2 uses the
dynamic draft method so the output projection can select the requested prefix.
A program exported with `--dflash2-pairtree` and wide enough `--forward-sizes`
runs PairTree DFlash2 unless `--dflash-serial-only` is given; see
[PairTree DFlash2 on CUDA](#pairtree-dflash2-on-cuda).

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
`invalid_tool_output`. Streaming may already have delivered reasoning before that
error. Tool calls are emitted only after the whole call set passes validation.

Empty reasoning options, null `exclude`/`enabled`, and `enabled=true` are no-ops. `effort` accepts low,
medium, or high, and `exclude` controls response visibility. Disabling reasoning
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
