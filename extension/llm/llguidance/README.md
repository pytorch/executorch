# Optional LLGuidance token constraints

`extension_llm_llguidance` adapts the pinned native LLGuidance C ABI to ExecuTorch's `batching::TokenConstraint`. A model supplies its tokenizer and a **locally trusted grammar**. The matcher constrains sampling starting at generated token zero. The adapter does not define a template, channel protocol, tool schema, transport, registry, or cache. It never loads a library path or grammar from a request or environment variable.

## Build and link

The CMake option is off by default. An enabled build uses an explicitly supplied **Linux x86-64** or **macOS arm64** SDK; it does not look for a system LLGuidance installation, fetch Rust code, or use a Python extension. From the ExecuTorch root:

```sh
cmake -S . -B build -DEXECUTORCH_BUILD_LLGUIDANCE=ON \
  -DEXECUTORCH_LLGUIDANCE_ROOT="$SDK" \
  -DEXECUTORCH_LLGUIDANCE_LIBRARY_SHA256="$TRUSTED_SHA256"
cmake --build build --target extension_llm_llguidance
```

```cmake
target_link_libraries(my_native_consumer PRIVATE extension_llm_llguidance)
```

The public header is `<executorch/extension/llm/llguidance/constraint.h>`; no LLGuidance C types cross it. The adapter has no CUDA, Python or model-specific dependency. `llguidance::llguidance` is the separate imported **C SDK** target. Only the encoder chosen by the application needs its tokenizer library. For Buck, a packaging environment can define `[executorch] llguidance_v1_11_0_dep` to a verified native SDK provider with the same header, binary and notices; only then does `//executorch/extension/llm/llguidance:constraint` exist. No OSS Buck SDK is bundled.

## Tokenizer configuration

`EXECUTORCH_BUILD_LLGUIDANCE` does not select a regex engine for the caller's tokenizer. In the root build, the LLM runner already enables PCRE2 lookahead for its native encoder. If you build a different consumer of the native HF tokenizer and its model's pre-tokenizer needs lookahead, configure that tokenizer with `-DSUPPORT_REGEX_LOOKAHEAD=ON`. The offline fixture below does not need it.

## Use

Create one `Tokenizer` for a model. Supply the **contents** of its Hugging Face `tokenizer.json`, its actual logits vocabulary size, the primary EOS and any additional real stop IDs. Optional `slices` are tokenizer optimization regexes (empty selects the SDK defaults), not grammar rules. The JSON config is not a substitute for exact tokenization: the callback must perform the model's own encoding with no automatic BOS/EOS or prompt formatting. The adapter never uses approximate greedy tokenization. The caller is responsible for making sure the JSON, IDs, tokenizer implementation/normalization and logits all correspond to the same model. Use `tokenize()` to verify known outputs, including merges and byte fragments, before serving a new tokenizer.

```cpp
namespace llg = executorch::extension::llm::llguidance;
using Token = executorch::extension::llm::batching::Token;

llg::TokenizerConfig config;
config.tokenizer_json = tokenizer_json;
config.vocab_size = vocab_size;
config.eos_token = eos_id;
config.additional_stop_tokens = extra_stop_ids;
config.encode = [hf_encoder](std::string_view bytes, std::vector<Token>& ids) {
  auto result = hf_encoder->encode(std::string(bytes), /*bos=*/0, /*eos=*/0);
  if (!result.ok()) return false;
  ids.assign(result->begin(), result->end());
  return true;
};

std::string error;
auto tokenizer = llg::Tokenizer::create(std::move(config), error);
if (!tokenizer) { /* handle error; do not continue unconstrained */ }
// Assuming create succeeded; grammar text is a trusted application asset.
auto root = tokenizer->compile(llg::GrammarKind::JsonSchema,
    R"({"type":"object","properties":{"answer":{"type":"boolean"}},"required":["answer"],"additionalProperties":false})", error);
if (!root) { /* handle error */ }
// Use separate cursors for separate sequences. Accept only retained tokens on
// the live cursor; the batching Runner does this when given SamplingParams.constraint.
```

* `compile()` accepts `Lark`, `Regex` or `JsonSchema`. It returns a matching root or `nullptr` and a diagnostic, not an unconstrained fallback. Validate the kind, size and trust of inputs at your application boundary; this is not a safe grammar compilation service for arbitrary clients.
* `Matcher::fill_mask` requires a nonnull buffer of **exactly** `(vocab_size + 31) / 32` `int32_t` words. On success bit `id % 32` of word `id / 32` means allowed; unused bits in the last word are zero. On failure discard the buffer. The C ABI takes a size in **bytes**; callers of this C++ adapter take words.
* A complete grammar (`accepting()`) may still admit further tokens. It may also be natively stopped before an actual EOS has been sampled. Only successful `accept()` of a configured stop sets `terminated()`; stops are masked out on incomplete prefixes. Terminal cursors cannot fill or consume. On a rejected ordinary token, discard that speculative cursor or fail its generation; the adapter does not offer undo/repair. `failed()` distinguishes SDK/callback errors from incomplete or accepting states.
* Every `clone()` / `fork()` owns separate mutable native matcher state and keeps its tokenizer/callback alive. Never use the same matcher concurrently (even `const` queries can run native parser work). Separate forks may be used on different threads. `compile()` is serialized per tokenizer; invocations of the retained encode callback are also serialized. Capture the encoder by ownership; it must agree with `tokenize_assumes_string` (default true; set false only for raw-byte encoders). Callbacks must not re-enter tokenization/compilation on the same instance. A false result or out-of-vocabulary callback ID poisons the shared tokenizer and its matchers; recreate the tokenizer to retry. Return false on failure, including when building without exceptions. In exception-enabled builds the adapter also catches an unexpected exception before it can cross the C ABI. Ordinary C++ allocation failures outside the callback follow the build's normal allocation policy.

## Verified SDK, packaging and tests

Pin **guidance-ai/llguidance** at `59008fe59404acbe2f36a5bb95b491d0f623f31f` (1.11.0). Use that revision’s `Cargo.lock` (SHA256 `a5e40ee56bd418c417c08ac9622e92fbcaf116f8588738ad500be71f23827b3d`), verified dependencies and Rust/Cargo 1.95.0. A host build targets **one** architecture. With the dependencies available locally, build the C library from that checkout and stage it in `$SDK`:

```sh
export CARGO_PROFILE_RELEASE_LTO=fat CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
mkdir -p "$SDK/include" "$SDK/lib" "$SDK/share/licenses/llguidance"
cp c/llguidance.h "$SDK/include/"
cp LICENSE "$SDK/share/licenses/llguidance/"
```

On Linux x86-64, use the target-matched sysroot/linker and `cargo build --frozen --release -p llguidance_c`, then copy `target/release/libllguidance.so` to `$SDK/lib/`. On an Apple Silicon Mac with Xcode command-line tools, build a Mach-O dylib with a relocatable install name:

```sh
export MACOSX_DEPLOYMENT_TARGET=11.0  # SDK minimum; the application may require newer macOS
cargo rustc --frozen --release --target aarch64-apple-darwin -p llguidance_c -- \
  -C link-arg=-Wl,-install_name,@rpath/libllguidance.dylib
cp target/aarch64-apple-darwin/release/libllguidance.dylib "$SDK/lib/"
lipo -archs "$SDK/lib/libllguidance.dylib"  # arm64
otool -D "$SDK/lib/libllguidance.dylib"     # @rpath/libllguidance.dylib
```

If you set `CARGO_TARGET_DIR`, use that directory in place of `target` above. Record the final binary’s SHA-256 in the SDK producer’s trusted manifest (after any signing); consumers must use **that architecture’s digest**. CMake verifies the header, notice and binary before linking, and checks the dylib install name on macOS. Keep the SDK immutable after verification.

The adapter provides build-tree targets only. It does not install the external SDK, export a `find_package(ExecuTorch)` component or bundle dependencies into a wheel. A distributing application must package the matching library and notices and configure its runtime search path. For example, a macOS executable in `bin/` with the dylib in `lib/` can use `INSTALL_RPATH "@loader_path/../lib"`; do not depend on an absolute build prefix or `DYLD_LIBRARY_PATH`. The macOS target is `arm64`, not an Intel/universal SDK or an iOS SDK. Other architectures, ROCm packaging and static Rust linkage are outside this integration.

Build the standalone offline test from the repository root (requires the populated tokenizer submodule and its dependencies; no model weights, network or GPU):

```sh
cmake -S extension/llm/llguidance -B llg-test -DEXECUTORCH_BUILD_LLGUIDANCE=ON \
  -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DEXECUTORCH_LLGUIDANCE_ROOT="$SDK" -DEXECUTORCH_LLGUIDANCE_LIBRARY_SHA256="$TRUSTED_SHA256"
cmake --build llg-test --target llguidance_constraint_test
ctest --test-dir llg-test -R '^llguidance_constraint_test$' --output-on-failure
```

`EXECUTORCH_TOKENIZERS_SOURCE` can point the standalone test at a separately populated checkout of the repository's tokenizer gitlink. `test/bytelevel.json` is an independently authored 261-ID byte-level BPE: raw bytes 0–255, merges `ok` and `no`, and special IDs 258–260. Its merge order makes exact `nok` encode as `n,ok` rather than greedy `no,k`. The test checks actual native HF encoding, split UTF-8 bytes, a JSON response from the initial grammar state, two alternative continuations, primary and alternate stop IDs, unused mask bits, two-thread fork independence, callback failure and ownership. This verifies the supported ByteLevel path, not correctness for every tokenizer or JSON Schema feature.
